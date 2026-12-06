#!/usr/bin/env python3
"""
Experimento 2: de onde vem a piora da deteccao de desconhecidas na PTQ, e como corrigir.

Reaproveita os checkpoints FP32 e as divisoes do Experimento 1 (nada e treinado de novo).
Cada configuracao abaixo e uma PTQ diferente do mesmo modelo FP32, avaliada com os mesmos
5 detectores. Linhas vao para <out>/results_ablation.csv com variant = abl_<config>.

Configuracoes (--configs, padrao: todas):
  base        o padrao do backend. No Mac/Pi (qnnpack): pesos por tensor, ativacoes com
              HistogramObserver. Deve reproduzir a ptq_int8 do Experimento 1.
  pc          pesos POR CANAL (ativacoes iguais a base)
  minmax      ativacoes com MinMaxObserver (pesos como na base)
  pc_minmax   por canal + MinMax
  w_only_pt   so os pesos quantizados (simulado, por tensor), ativacoes em FP32
  w_only_pc   so os pesos quantizados (simulado, por canal), ativacoes em FP32
  fc32        base, mas com a ultima camada linear em FP32
  cls32       base, mas com o classificador inteiro em FP32 (MobileNets)
  last1       base, com o ultimo bloco de features + classificador em FP32 (MobileNets)
  last3       base, com os 3 ultimos blocos + classificador em FP32 (MobileNets)
  pc_fc32     por canal + ultima camada em FP32
  cal25       base, calibracao com 25 imagens
  cal400      base, calibracao com 400 imagens

Isolamento das camadas depthwise (convolucoes com groups == canais de entrada):
  w_only_dw    so os pesos das depthwise quantizados (simulado, por tensor), o resto em FP32
  w_only_nodw  os pesos de todas as camadas, MENOS as depthwise (simulado, por tensor)
  dw_pt        INT8 completo: por tensor so nas depthwise, por canal no resto
  dw_pc        INT8 completo: por canal so nas depthwise, por tensor no resto (padrao)

Sensibilidade por tipo de camada (so os pesos daquele tipo, por tensor, o resto em FP32):
  w_only_stem  convolucao 3x3 de entrada
  w_only_pw    convolucoes pointwise 1x1 de expansao e de projecao dos blocos
  w_only_se    convolucoes 1x1 do squeeze-and-excitation (so MobileNetV3)
  w_only_head  ultima convolucao 1x1 e camadas lineares do classificador
  w_only_none  nenhum peso quantizado: o FP32 avaliado no mesmo dispositivo (referencia para --fp32-device)
  (as depthwise sao a w_only_dw acima)

Pesos ou ativacoes?
  a_only       so as ATIVACOES quantizadas (simulado: as faixas calibradas da base, por tensor, em
               UINT8), pesos em FP32. Junto com w_only_pt e w_only_pc separa o erro das ativacoes
               do erro dos pesos: se a pc ainda degrada e a a_only degrada igual, o problema e das ativacoes.

Modelos do modo FX (efficientnet_lite0, mobilenetv4_conv_small): base, pc, a_only, w_only_pt,
w_only_pc, w_only_none, w_only_dw e w_only_nodw.

Correcoes para a cabeca da MobileNetV4 (a saida da conv_head, o vetor de 1280 dimensoes usado
como feature, tem canais extremos: o canal mediano usa ~2 dos 256 niveis):
  pc_head32    pesos por canal, com conv_head + classificador inteiros em FP32
  pc_head_dyn  pesos por canal no corpo; conv_head (1x1 sobre o vetor ja agregado, equivalente a
               uma camada linear) e classificador com quantizacao DINAMICA: pesos INT8, saida em
               ponto flutuante. Mesmo tamanho do INT8, sem a escala unica na saida da conv_head.

Onde estao as ativacoes que estragam a MobileNetV4 (estagios: stem, blocks.0 a blocks.4, head):
  a_only_<estagio>  so as ativacoes daquele estagio quantizadas (simulado), o resto em FP32
  pc_fp32_<estagio> INT8 real com pesos por canal, com aquele estagio inteiro em FP32
  pc_fp32_b2late    so a metade final do bloco 2 (blocks.2.3 a 2.5, onde estao as faixas extremas) em FP32
  pc_fp32_b2_b30    bloco 2 e o primeiro bloco do estagio 3 (blocks.3.0) em FP32: a saida do bloco 2
                    (valores ate ~2400) e quantizada na entrada do blocks.3.0, entao ela tambem fica em FP32
  pc_fp32_b2late_b30  blocks.2.3 a 2.5 e blocks.3.0 em FP32

Escolha automatica, sem rotulos, do que fica em FP32 (auto_mixed.py):
  auto_s0 ... auto_s5  o modelo de cada passo do algoritmo guloso (s0 = INT8 com pesos por canal).
               A distorcao de cada passo, medida em imagens de treino sem rotulo, vai para
               auto_steps.csv, e a sensibilidade de cada unidade para auto_sensitivity.csv. A regra
               "menor passo com distorcao <= tau" e aplicada depois, na analise.
  autod_s0 ... autod_s5  o mesmo, mas a cabeca, quando escolhida, recebe quantizacao dinamica em
               vez de FP32 (so MobileNetV4). Passos em auto_steps_dyn.csv.

Com --act-stats, grava act_stats.csv: para cada ponto de quantizacao de ativacao (calibracao da
base), o maior valor absoluto por canal, a razao entre o canal maximo e o canal mediano e quantos
dos 256 niveis o canal mediano usa. Razoes grandes indicam canais com valores extremos, que uma
escala unica por tensor nao comporta.

Tambem mede, com --layer-error, o erro relativo de quantizacao bloco a bloco
(||INT8 - FP32|| / ||FP32||) em imagens conhecidas e desconhecidas: layer_error.csv.

Uso:
  python exp2_ptq_ablation.py --dataset-name macro --out results_macro --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.ao.nn.intrinsic as nni
from torch.ao.quantization import (DeQuantStub, HistogramObserver, MinMaxObserver, QConfig, convert,
                                   default_per_channel_weight_observer, default_weight_observer,
                                   get_default_qconfig, prepare)

import fsrood as F
import run_exp1 as R

STAGES = ["stem", "b0", "b1", "b2", "b3", "b4", "head"]
STAGE_CONFIGS = ([f"a_only_{st}" for st in STAGES] + [f"pc_fp32_{st}" for st in STAGES if st.startswith("b")]
                 + ["pc_fp32_b2late", "pc_fp32_b2_b30", "pc_fp32_b2late_b30"])
AUTO_CONFIGS = [f"auto_s{k}" for k in range(6)] + [f"autod_s{k}" for k in range(6)]
FP32_MODULES = {f"pc_fp32_b{k}": [f"blocks.{k}"] for k in range(5)}
FP32_MODULES["pc_fp32_b2late"] = ["blocks.2.3", "blocks.2.4", "blocks.2.5"]
FP32_MODULES["pc_fp32_b2_b30"] = ["blocks.2", "blocks.3.0"]
FP32_MODULES["pc_fp32_b2late_b30"] = ["blocks.2.3", "blocks.2.4", "blocks.2.5", "blocks.3.0"]
CONFIGS = ["base", "pc", "minmax", "pc_minmax", "w_only_pt", "w_only_pc", "fc32", "cls32",
           "last1", "last3", "pc_fc32", "cal25", "cal400",
           "w_only_dw", "w_only_nodw", "dw_pt", "dw_pc",
           "w_only_stem", "w_only_pw", "w_only_se", "w_only_head", "w_only_none", "a_only", "pc_head32", "pc_head_dyn"] + STAGE_CONFIGS + AUTO_CONFIGS
DW_CONFIGS = ["w_only_dw", "w_only_nodw", "dw_pt", "dw_pc"]
TYPE_CONFIGS = ["w_only_dw", "w_only_nodw", "w_only_stem", "w_only_pw", "w_only_se", "w_only_head"]
FP32_CONFIGS = TYPE_CONFIGS + ["w_only_pt", "w_only_pc", "w_only_none"]   # modelos FP32 (pesos simulados)
FX_CONFIGS = ["base", "pc", "a_only", "w_only_pt", "w_only_pc", "w_only_none", "w_only_dw", "w_only_nodw",
              "pc_head32", "pc_head_dyn"] + STAGE_CONFIGS + AUTO_CONFIGS
HEAD_CONFIGS = ["pc_head32", "pc_head_dyn"] + STAGE_CONFIGS       # so mobilenetv4_conv_small


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../base")
    ap.add_argument("--layout", default="auto", choices=["auto", "filename", "folders"])
    ap.add_argument("--class-digits", type=int, default=2)
    ap.add_argument("--groups", default=None, help="o mesmo CSV de grupos usado no Experimento 1")
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--out", required=True, help="pasta do Experimento 1 (com ckpt/ e splits/)")
    ap.add_argument("--backbones", nargs="+", default=["mobilenet_v3_large"], choices=F.BACKBONES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--short-side", type=int, default=672)
    ap.add_argument("--group-split", choices=["images", "count"], default="images",
                    help="com --groups: fracoes 60/20/20 sobre imagens (padrao) ou sobre grupos (arvores)")
    ap.add_argument("--exif-transpose", action="store_true",
                    help="aplica a rotacao do EXIF ao montar o cache (fotos de celular, base de cascas)")
    ap.add_argument("--max-patches", type=int, default=12)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--qengine", default="auto")
    ap.add_argument("--calib-images", type=int, default=100)
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=0, help="limita as threads do PyTorch (servidor)")
    ap.add_argument("--auto-images", type=int, default=64,
                    help="imagens de treino (sem rotulo, fora da calibracao) para medir a distorcao em auto_s*")
    ap.add_argument("--act-stats", action="store_true",
                    help="grava act_stats.csv com a faixa das ativacoes por canal (calibracao da base)")
    ap.add_argument("--fp32-device", default="cpu",
                    help="dispositivo para as configuracoes so de pesos (modelos FP32): cpu, mps, cuda ou auto. "
                         "Fora da CPU a latencia nao e medida. Compare sempre com a w_only_none do mesmo dispositivo.")
    ap.add_argument("--save-scores", action="store_true")
    ap.add_argument("--save-feats", action="store_true")
    ap.add_argument("--layer-error", action="store_true", help="mede o erro bloco a bloco (base e pc)")
    ap.add_argument("--layer-error-images", type=int, default=40, help="imagens de cada grupo")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Construcao das variantes
# ---------------------------------------------------------------------------

def qconfig_for(cfg, engine):
    base = get_default_qconfig(engine)
    per_channel = cfg.startswith("pc")
    minmax = "minmax" in cfg
    act = MinMaxObserver.with_args(reduce_range=(engine != "qnnpack")) if minmax else base.activation
    # sem "pc": o observador de pesos padrao do backend (por tensor no qnnpack, usado no Mac e no
    # Raspberry Pi; ja por canal no x86, onde base e pc coincidem)
    w = default_per_channel_weight_observer if per_channel else base.weight
    return QConfig(activation=act, weight=w)


def _float_region(model, name, cfg):
    """Marca como FP32 (qconfig None) a parte final do modelo, com um DeQuantStub na fronteira."""
    if cfg in ("fc32", "pc_fc32"):
        head = F.head_of(model, name)
        head.qconfig = None
        wrapped = nn.Sequential(DeQuantStub(), head)
        if name == "mobilenet_v3_large":
            model.classifier[3] = wrapped
        elif name == "mobilenet_v2":
            model.classifier[1] = wrapped
        else:
            model.fc = wrapped
        return
    if not name.startswith("mobilenet"):
        raise ValueError(f"{cfg} so esta implementado para MobileNets")
    feats = model.features
    k = {"cls32": len(feats), "last1": len(feats) - 1, "last3": len(feats) - 3}[cfg]
    if k < len(feats):
        for i in range(k, len(feats)):
            feats[i].qconfig = None
        feats[k] = nn.Sequential(DeQuantStub(), feats[k])
        model.classifier.qconfig = None
    else:
        model.classifier.qconfig = None
        model.classifier = nn.Sequential(DeQuantStub(), model.classifier)
    if hasattr(model, "avgpool"):
        model.avgpool.qconfig = None


def is_depthwise(mod):
    """Convolucao depthwise: um filtro por canal de entrada (groups == in_channels > 1)."""
    if isinstance(mod, nni._FusedModule):
        mod = mod[0]
    return isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups == mod.in_channels


def layer_type(qname, mod, n_features):
    """Tipo de uma camada com pesos das MobileNets: stem, dw, se, head ou pw."""
    if isinstance(mod, nn.Linear):
        return "head"
    if mod.in_channels == 3:
        return "stem"
    if is_depthwise(mod):
        return "dw"
    if ".fc1" in qname or ".fc2" in qname:
        return "se"
    if qname.startswith(f"features.{n_features - 1}."):
        return "head"
    return "pw"


@torch.no_grad()
def _fake_quant_weights(model, per_channel, only=None):
    """Quantiza e desquantiza so os pesos (INT8 simetrico), mantendo ativacoes em FP32.
    only: None (todas as camadas), "nodw" (todas menos as depthwise) ou um tipo de layer_type
    ("dw", "stem", "pw", "se", "head")."""
    nf = len(model.features) if hasattr(model, "features") else 0
    for qname, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if not isinstance(mod, (nn.Conv2d, nn.Linear)) or w is None:
            continue
        if only == "nodw":
            if is_depthwise(mod):
                continue
        elif only == "dw_any":                       # so depthwise, sem depender dos nomes das camadas
            if not is_depthwise(mod):
                continue
        elif only is not None and layer_type(qname, mod, nf) != only:
            continue
        if per_channel:
            amax = w.abs().flatten(1).amax(1).clamp(min=1e-12)
            scale = (amax / 127).view(-1, *([1] * (w.dim() - 1)))
        else:
            scale = (w.abs().max().clamp(min=1e-12) / 127)
        mod.weight.copy_(torch.clamp(torch.round(w / scale), -127, 127) * scale)


def _prepare_calibrated(fp32, name, qc, calib, cache_map, args, hooks=None):
    """Modelo preparado (observadores inseridos) e calibrado, sem converter. Eager ou FX."""
    m = copy.deepcopy(fp32).cpu().eval()
    if name in F.FX_MODELS:
        from torch.ao.quantization import QConfigMapping
        from torch.ao.quantization.quantize_fx import prepare_fx
        m = prepare_fx(m, QConfigMapping().set_global(qc), F._example_input(calib, cache_map, args))
    else:
        m.fuse_model(is_qat=False)
        m.qconfig = qc
        prepare(m, inplace=True)
    handles = [o.register_forward_hook(hooks) for _, o in act_observers(m)] if hooks else []
    for p, _ in calib:
        m(F.load_patches(cache_map[p], args.max_patches))
    for h in handles:
        h.remove()
    return m


def act_observers(m):
    """(nome, observador) de cada ponto de quantizacao de ativacao de um modelo preparado."""
    from torch.ao.quantization.observer import ObserverBase
    return [(n, o) for n, o in m.named_modules()
            if isinstance(o, ObserverBase) and n.split(".")[-1].startswith("activation_post_process")]


def _producer_names(m):
    """No modo FX, o nome da camada cuja saida cada observador mede (no eager o proprio nome diz)."""
    names = {}
    graph = getattr(m, "graph", None)
    if graph is None:
        return names
    for node in graph.nodes:
        if node.op == "call_module" and "activation_post_process" in str(node.target) and node.args:
            src = node.args[0]
            names[str(node.target)] = str(src.target) if src.op == "call_module" else str(src.name)
    return names


class _FakeQuantAct(nn.Module):
    """Quantiza e desquantiza a ativacao com a escala e o zero calibrados pelo observador."""
    def __init__(self, obs):
        super().__init__()
        s, z = obs.calculate_qparams()
        self.scale, self.zp = float(s.reshape(-1)[0]), int(z.reshape(-1)[0])
        self.qmin, self.qmax = int(obs.quant_min), int(obs.quant_max)

    def forward(self, x):
        return torch.fake_quantize_per_tensor_affine(x, self.scale, self.zp, self.qmin, self.qmax)


def _stage_of_observers(prepared):
    """MobileNetV4 (FX): estagio de cada observador, pela ultima camada executada antes dele."""
    st, last = {}, None
    for node in prepared.graph.nodes:
        if node.op != "call_module":
            continue
        t = str(node.target)
        if "activation_post_process" in t:
            if last is None or last.startswith(("conv_stem", "bn1")):
                st[t] = "stem"
            elif last.startswith("blocks."):
                st[t] = "b" + last.split(".")[1]
            else:
                st[t] = "head"
        else:
            last = t
    return st


def _activation_only(prepared, stage=None):
    """Troca cada observador de ativacao por quantizacao simulada; pesos continuam em FP32
    (com o BN ja fundido nas convolucoes, como no modelo INT8). stage: so aquele estagio."""
    st = _stage_of_observers(prepared) if stage else {}
    for n, o in act_observers(prepared):
        if stage and st.get(n) != stage:
            parent = prepared
            *path, last = n.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, nn.Identity())
            continue
        parent = prepared
        *path, last = n.split(".")
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, last, _FakeQuantAct(o))
    return prepared


@torch.no_grad()
def act_stats(fp32, name, calib, cache_map, args, engine):
    """Faixa das ativacoes por canal, nos pontos de quantizacao da base."""
    chmax = {}

    def hook(mod, inp, _out):
        x = inp[0].detach().float()
        a = x.abs().amax(dim=(0, 2, 3)) if x.dim() == 4 else x.abs().reshape(-1, x.shape[-1]).amax(0)
        k = id(mod)
        chmax[k] = a if k not in chmax else torch.maximum(chmax[k], a)

    m = _prepare_calibrated(fp32, name, qconfig_for("base", engine), calib, cache_map, args, hooks=hook)
    prod = _producer_names(m)
    rows = []
    for i, (n, o) in enumerate(act_observers(m)):
        a = chmax.get(id(o))
        if a is None:
            continue
        s, _ = o.calculate_qparams()
        s = float(s.reshape(-1)[0])
        med = float(a.median())
        rows.append(dict(order=i, point=prod.get(n, n.replace(".activation_post_process", "")),
                         n_channels=int(a.numel()), absmax=float(a.max()), median_ch_absmax=med,
                         ratio_max_median=float(a.max()) / max(med, 1e-12), scale=s,
                         median_ch_levels=med / max(s, 1e-12)))
    return rows


class _MNv4Head(nn.Module):
    """Cabeca da MobileNetV4 depois do pooling: conv_head 1x1 + BN como camada linear, ReLU e classificador."""
    def __init__(self, m):
        super().__init__()
        conv, bn = m.conv_head, m.norm_head[0]
        std = torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight.flatten(1) * (bn.weight / std)[:, None]
        b = bn.bias - bn.running_mean * bn.weight / std
        if conv.bias is not None:
            b = b + conv.bias * bn.weight / std
        self.fc_head = nn.Linear(w.shape[1], w.shape[0])
        self.fc_head.weight.data.copy_(w)
        self.fc_head.bias.data.copy_(b)
        self.act = nn.ReLU()
        self.classifier = copy.deepcopy(m.classifier)

    def forward(self, x):
        return self.classifier(self.act(self.fc_head(x.flatten(1))))


def _mnv4_head_variant(fp32, cfg, calib, cache_map, args, engine):
    from torch.ao.quantization import QConfigMapping, quantize_dynamic
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    qc = qconfig_for("pc", engine)
    if cfg.startswith("a_only_"):
        prepared = _prepare_calibrated(fp32, "mobilenetv4_conv_small", qconfig_for("base", engine),
                                       calib, cache_map, args)
        return _activation_only(prepared, stage=cfg.split("_")[-1]).eval()
    if cfg in FP32_MODULES:
        qm = QConfigMapping().set_global(qc)
        for n in FP32_MODULES[cfg]:
            qm = qm.set_module_name(n, None)
        m = prepare_fx(copy.deepcopy(fp32).cpu().eval(), qm, F._example_input(calib, cache_map, args))
        for p, _ in calib:
            m(F.load_patches(cache_map[p], args.max_patches))
        return convert_fx(m).eval()
    if cfg == "pc_head32":
        qm = QConfigMapping().set_global(qc)
        for n in ("conv_head", "norm_head", "act2", "flatten", "classifier"):
            qm = qm.set_module_name(n, None)
        m = prepare_fx(copy.deepcopy(fp32).cpu().eval(), qm, F._example_input(calib, cache_map, args))
        for p, _ in calib:
            m(F.load_patches(cache_map[p], args.max_patches))
        return convert_fx(m).eval()
    # pc_head_dyn: corpo INT8 (FX) ate o pooling, cabeca com quantizacao dinamica
    src = copy.deepcopy(fp32).cpu().eval()
    head = _MNv4Head(src).eval()
    for n in ("conv_head", "norm_head", "act2", "flatten", "classifier"):
        setattr(src, n, nn.Identity())
    body = prepare_fx(src, QConfigMapping().set_global(qc), F._example_input(calib, cache_map, args))
    for p, _ in calib:
        body(F.load_patches(cache_map[p], args.max_patches))
    body = convert_fx(body).eval()
    head = quantize_dynamic(head, {nn.Linear}, dtype=torch.qint8)
    return nn.Sequential(body, head).eval()


@torch.no_grad()
def build_variant(fp32, name, cfg, calib, cache_map, args, engine):
    if cfg == "a_only":
        return _activation_only(_prepare_calibrated(fp32, name, qconfig_for("base", engine), calib,
                                                    cache_map, args)).eval()
    if cfg in HEAD_CONFIGS:
        return _mnv4_head_variant(fp32, cfg, calib, cache_map, args, engine)
    if name in F.FX_MODELS:
        if cfg in ("base", "pc"):
            return F.ptq_int8(fp32, calib, cache_map, args, engine, name=name, per_channel=(cfg == "pc"))
        from torch.ao.quantization.quantize_fx import fuse_fx
        m = fuse_fx(copy.deepcopy(fp32).cpu().eval())      # conv + BN (+ ReLU) fundidos, como no INT8
        if cfg == "w_only_none":
            return m
        only = {"w_only_dw": "dw", "w_only_nodw": "nodw"}.get(cfg)
        if only == "dw":
            _fake_quant_weights(m, per_channel=False, only="dw_any")
        else:
            _fake_quant_weights(m, per_channel=cfg.endswith("pc"), only=only)
        return m
    m = copy.deepcopy(fp32).cpu().eval()
    m.fuse_model(is_qat=False)
    if cfg == "w_only_none":
        return m
    if cfg in TYPE_CONFIGS:
        _fake_quant_weights(m, per_channel=False, only=cfg.split("_")[-1])
        return m
    if cfg.startswith("w_only"):
        _fake_quant_weights(m, per_channel=cfg.endswith("pc"))
        return m
    if cfg in ("dw_pt", "dw_pc"):
        # o qconfig do modulo (fundido ou nao) define o observador dos pesos daquela camada
        rest, dw = ("pc", "base") if cfg == "dw_pt" else ("base", "pc")
        m.qconfig = qconfig_for(rest, engine)
        dwq = qconfig_for(dw, engine)
        for mod in m.modules():
            if is_depthwise(mod):
                mod.qconfig = dwq
                if isinstance(mod, nni._FusedModule):
                    mod[0].qconfig = dwq
    else:
        m.qconfig = qconfig_for(cfg, engine)
    if cfg in ("fc32", "pc_fc32", "cls32", "last1", "last3"):
        _float_region(m, name, cfg)
    prepare(m, inplace=True)
    for p, _ in calib:
        m(F.load_patches(cache_map[p], args.max_patches))
    convert(m, inplace=True)
    return m.eval()


# ---------------------------------------------------------------------------
# Erro bloco a bloco
# ---------------------------------------------------------------------------

def blocks_of(model, name):
    if name.startswith("mobilenet"):
        return [(f"features.{i}", b) for i, b in enumerate(model.features)] + [("logits", None)]
    return [(n, getattr(model, n)) for n in ("layer1", "layer2", "layer3", "layer4")] + [("logits", None)]


@torch.no_grad()
def layer_error(fp32, qm, name, items, cache_map, args):
    def collect(model):
        outs = {}
        hooks = []
        for n, b in blocks_of(model, name):
            if b is None:
                continue
            def h(_m, _i, o, n=n):
                o = o.dequantize() if o.is_quantized else o
                outs[n] = o.float()
            hooks.append(b.register_forward_hook(h))
        return outs, hooks

    rows = []
    of, hf = collect(fp32)
    oq, hq = collect(qm)
    try:
        for p, _ in items:
            x = F.load_patches(cache_map[p], args.max_patches)
            lf, lq = fp32(x), qm(x)
            lq = lq.dequantize() if lq.is_quantized else lq
            errs = {n: float((oq[n] - of[n]).norm() / of[n].norm().clamp(min=1e-12)) for n in of}
            errs["logits"] = float((lq - lf).norm() / lf.norm().clamp(min=1e-12))
            rows.append(errs)
    finally:
        for h in hf + hq:
            h.remove()
    return rows


# ---------------------------------------------------------------------------

def main():
    args = parse()
    F.raise_open_files_limit()
    out = Path(args.out)
    engine = F.pick_qengine(args.qengine)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    fp32_dev = args.fp32_device
    if fp32_dev == "auto":
        fp32_dev = ("cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    if fp32_dev == "cuda" and not torch.cuda.is_available():
        print("[aviso] cuda indisponivel, usando cpu")
        fp32_dev = "cpu"
    if fp32_dev == "mps" and not torch.backends.mps.is_available():
        print("[aviso] mps indisponivel, usando cpu")
        fp32_dev = "cpu"
    print(f"[info] torch {torch.__version__} | engine INT8 = {engine} | modelos FP32 em {fp32_dev}")
    classes, samples = F.discover(args.data, args.layout, args.class_digits)
    cache_map = F.build_cache(samples, args.data, args.cache or Path(args.data).resolve().parent / "cache",
                              args.short_side, exif_transpose=args.exif_transpose)
    groups = F.load_groups(args.groups, args.data, samples) if args.groups else None
    csv_path = out / "results_ablation.csv"
    done = R.done_keys(csv_path)
    le_path = out / "layer_error.csv"
    le_done = set()
    if le_path.exists():
        with open(le_path) as f:
            le_done = {(r["dataset"], int(r["seed"]), r["backbone"], r["config"]) for r in csv.DictReader(f)}

    for seed in args.seeds:
        split = F.make_split(classes, samples, seed, 0.5, groups=groups, group_split=args.group_split)
        sp = out / "splits" / f"{args.dataset_name}_seed{seed}.json"
        if sp.exists():
            import json
            saved = json.load(open(sp))
            if saved["known_classes"] != split["known_classes"]:
                raise RuntimeError(f"divisao da semente {seed} difere da gravada em {sp}")
        nk, nu = len(split["known_classes"]), len(split["unknown_classes"])
        rng = np.random.RandomState(seed)
        # RandomState.choice(sem reposicao) = permutation()[:n]: as 100 primeiras sao exatamente
        # as imagens de calibracao da ptq_int8 do Experimento 1
        perm = rng.permutation(len(split["train"]))
        for name in args.backbones:
            ckpt = out / "ckpt" / f"{args.dataset_name}_{name}_seed{seed}_fp32.pt"
            if not ckpt.exists():
                print(f"[skip] sem checkpoint {ckpt.name} (rode o Experimento 1 antes)")
                continue
            fp32 = F.build_model(name, nk, pretrained=False)
            fp32.load_state_dict(torch.load(ckpt, map_location="cpu"))
            fp32.eval()
            if args.act_stats:
                as_path = out / "act_stats.csv"
                as_done = set()
                if as_path.exists():
                    with open(as_path) as f:
                        as_done = {(r["dataset"], int(r["seed"]), r["backbone"]) for r in csv.DictReader(f)}
                if (args.dataset_name, seed, name) not in as_done:
                    calib = [split["train"][i] for i in perm[:min(args.calib_images, len(perm))]]
                    st = [dict(dataset=args.dataset_name, seed=seed, backbone=name, **r)
                          for r in act_stats(fp32, name, calib, cache_map, args, engine)]
                    new = not as_path.exists()
                    with open(as_path, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(st[0]))
                        if new:
                            w.writeheader()
                        w.writerows(st)
                    r = np.array([x["ratio_max_median"] for x in st])
                    lv = np.array([x["median_ch_levels"] for x in st])
                    print(f"  [act_stats] {name} s{seed}: {len(st)} pontos | razao max/mediana: mediana "
                          f"{np.median(r):.1f}, maior {r.max():.0f} | niveis do canal mediano: mediana "
                          f"{np.median(lv):.1f}, menor {lv.min():.1f}")
            ctx = dict(dataset=args.dataset_name, seed=seed, backbone=name, n_known=nk, n_unknown=nu,
                       n_test_known=len(split["test_known"]), n_test_unknown=len(split["test_unknown"]),
                       qengine=engine, torch=torch.__version__)
            for cfg in args.configs:
                if name in F.FX_MODELS and cfg not in FX_CONFIGS:
                    continue
                if cfg in HEAD_CONFIGS and name != "mobilenetv4_conv_small":
                    continue
                if cfg in AUTO_CONFIGS and cfg != "auto_s0" and name not in F.FX_MODELS:
                    continue
                if cfg.startswith("autod_") and name != "mobilenetv4_conv_small":
                    continue
                if (cfg in ("cls32", "last1", "last3") + tuple(TYPE_CONFIGS) and not name.startswith("mobilenet")
                        and name not in F.FX_MODELS):
                    continue
                if cfg in ("w_only_dw", "w_only_nodw") and not (name.startswith("mobilenet") or name in F.FX_MODELS):
                    continue
                if cfg == "w_only_se" and name != "mobilenet_v3_large":
                    continue
                v = f"abl_{cfg}"
                if (args.dataset_name, seed, name, v) in done:
                    continue
                n_cal = {"cal25": 25, "cal400": 400}.get(cfg, args.calib_images)
                calib = [split["train"][i] for i in perm[:min(n_cal, len(perm))]]
                t0 = time.time()
                if cfg in AUTO_CONFIGS:
                    import auto_mixed
                    args._seed = seed
                    n0 = min(args.calib_images, len(perm))
                    sel = perm[n0:n0 + args.auto_images]
                    if len(sel) < args.auto_images:                 # base pequena: reaproveita a calibracao
                        sel = perm[:args.auto_images]
                    sens = [split["train"][i] for i in sel]
                    steps = auto_mixed.plan(fp32, name, calib, sens, cache_map, args, engine,
                                            qconfig_for, act_observers,
                                            head="dyn" if cfg.startswith("autod_") else "fp32")
                    k = int(cfg.split("_s")[-1])
                    if k >= len(steps):
                        continue
                    qm = steps[k][2]
                else:
                    qm = build_variant(fp32, name, cfg, calib, cache_map, args, engine)
                dev = fp32_dev if cfg in FP32_CONFIGS else "cpu"
                rows = R.evaluate(qm, name, split, cache_map, args, dict(ctx, variant=v),
                                  device=dev)
                R.append_rows(csv_path, rows)
                byd = {r["detector"]: r for r in rows}
                print(f"[{v}] {name} s{seed}: acc={rows[0]['acc']:.4f} | FPR95 energy={byd['energy']['fpr95']:.3f} "
                      f"knn={byd['knn']['fpr95']:.3f} | {rows[0]['size_mb']:.1f} MB | {dev} | {time.time() - t0:.0f}s")

                if args.layer_error and cfg in ("base", "pc") and name not in F.FX_MODELS and (args.dataset_name, seed, name, cfg) not in le_done:
                    n = args.layer_error_images
                    rs = np.random.RandomState(seed + 1000)
                    sel_k = [split["test_known"][i] for i in rs.choice(len(split["test_known"]),
                             min(n, len(split["test_known"])), replace=False)]
                    sel_u = [split["test_unknown"][i] for i in rs.choice(len(split["test_unknown"]),
                             min(n, len(split["test_unknown"])), replace=False)]
                    fq = copy.deepcopy(fp32).eval()
                    fq.fuse_model(is_qat=False)          # mesma estrutura de blocos do modelo INT8
                    le_rows = []
                    for grp, items in (("known", sel_k), ("unknown", sel_u)):
                        errs = layer_error(fq, qm, name, items, cache_map, args)
                        for blk in errs[0]:
                            vals = [e[blk] for e in errs]
                            le_rows.append(dict(dataset=args.dataset_name, seed=seed, backbone=name, config=cfg,
                                                group=grp, block=blk, rel_err_mean=float(np.mean(vals)),
                                                rel_err_std=float(np.std(vals)), n_images=len(vals)))
                    new = not le_path.exists()
                    with open(le_path, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(le_rows[0]))
                        if new:
                            w.writeheader()
                        w.writerows(le_rows)
                    print(f"  [layer_error] {cfg}: logits known={[r for r in le_rows if r['block']=='logits' and r['group']=='known'][0]['rel_err_mean']:.3f} "
                          f"unknown={[r for r in le_rows if r['block']=='logits' and r['group']=='unknown'][0]['rel_err_mean']:.3f}")
    print(f"\n[ok] {csv_path}")


if __name__ == "__main__":
    main()

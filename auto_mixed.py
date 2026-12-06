"""Escolha automatica, sem rotulos, das partes da rede que ficam em FP32 no modelo INT8.

Ideia: a deteccao de especies desconhecidas depende da feature penultima (kNN, Mahalanobis) e dos
logits (MSP, energia). Medimos o quanto a quantizacao distorce essa feature numa amostra de imagens
de treino SEM rotulo (distorcao = media de 1 - cosseno entre a feature FP32 e a do modelo
quantizado) e protegemos, em ordem de sensibilidade, as unidades da rede que mais a distorcem.

Unidades: o stem, cada sub-bloco (blocks.i.j nos modelos timm) e a cabeca, na ordem de execucao.

Passos, para um modelo FP32 ja treinado:
  1. Sensibilidade de cada unidade: so as ativacoes produzidas naquela unidade quantizadas
     (simulado, com as faixas da calibracao), o resto em FP32. Distorcao d_u.
  2. Guloso: em ordem decrescente de d_u, coloca a unidade u e a seguinte em FP32. A seguinte entra
     porque o tensor que sai de u so fica em ponto flutuante se quem o consome tambem estiver em
     FP32 (senao ele e quantizado na entrada do proximo bloco). A cada passo constroi o INT8 real
     (pesos por canal) e mede a distorcao D.
  3. Para uma tolerancia tau, usa o menor prefixo com D <= tau. Se o INT8 com pesos por canal ja
     tem D <= tau, nada fica em FP32.

Variante "dyn" (so MobileNetV4): quando a cabeca e escolhida, em vez de FP32 ela recebe
quantizacao dinamica (pesos INT8, saida em ponto flutuante), que tem o tamanho do INT8.

So para modelos do modo FX (EfficientNet-Lite0, MobileNetV4). Nos modelos eager do torchvision o
passo 1 a 3 nao se aplica (pedacos em FP32 exigiriam QuantStub/DeQuantStub manuais): a funcao
devolve o INT8 com pesos por canal e registra a distorcao dele, o que ja diz se a regra mandaria
proteger alguma parte.
"""
import copy
import csv
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import fsrood as F

_CACHE = {}


def _units(fp32):
    """[(nome da unidade, [modulos])] na ordem de execucao (modelos timm)."""
    children = [n for n, _ in fp32.named_children()]
    sub = sorted((n for n, _ in fp32.named_modules() if re.fullmatch(r"blocks\.\d+\.\d+", n)),
                 key=lambda s: tuple(int(x) for x in s.split(".")[1:]))
    i = children.index("blocks")
    units = [("stem", children[:i])] + [(s, [s]) for s in sub] + [("head", children[i + 1:])]
    return [(u, m) for u, m in units if m]


def _unit_of_module(target, units):
    for u, mods in units:
        for m in mods:
            if target == m or target.startswith(m + "."):
                return u
    return None


@torch.no_grad()
def _features(model, items, cache_map, args):
    head = F.head_of(model, "")
    out = []
    h = head.register_forward_hook(lambda mo, i, o: out.append(
        (i[0].dequantize() if i[0].is_quantized else i[0]).float().flatten(1)))
    for p, _ in items:
        model(F.load_patches(cache_map[p], args.max_patches))
    h.remove()
    return torch.cat(out)


def _distortion(f_ref, f):
    return float((1 - nn.functional.cosine_similarity(f_ref, f, dim=1)).mean())


def _prepared(fp32, qc, calib, cache_map, args):
    from torch.ao.quantization import QConfigMapping
    from torch.ao.quantization.quantize_fx import prepare_fx
    m = prepare_fx(copy.deepcopy(fp32).cpu().eval(), QConfigMapping().set_global(qc),
                   F._example_input(calib, cache_map, args))
    with torch.no_grad():
        for p, _ in calib:
            m(F.load_patches(cache_map[p], args.max_patches))
    return m


def _int8_with_fp32(fp32, qc, fp32_modules, calib, cache_map, args, dyn_head_mods=None):
    from torch.ao.quantization import QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    if dyn_head_mods:
        from torch.ao.quantization import quantize_dynamic
        from exp2_ptq_ablation import _MNv4Head
        src = copy.deepcopy(fp32).cpu().eval()
        head = _MNv4Head(src).eval()
        for n in ("conv_head", "norm_head", "act2", "flatten", "classifier"):
            setattr(src, n, nn.Identity())
        body = _int8_with_fp32(src, qc, [m for m in fp32_modules if m not in dyn_head_mods],
                               calib, cache_map, args)
        return nn.Sequential(body, quantize_dynamic(head, {nn.Linear}, dtype=torch.qint8)).eval()
    qm = QConfigMapping().set_global(qc)
    for n in fp32_modules:
        qm = qm.set_module_name(n, None)
    m = prepare_fx(copy.deepcopy(fp32).cpu().eval(), qm, F._example_input(calib, cache_map, args))
    with torch.no_grad():
        for p, _ in calib:
            m(F.load_patches(cache_map[p], args.max_patches))
    return convert_fx(m).eval()


def _log(args, rows, fname):
    path = Path(args.out) / fname
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def plan(fp32, name, calib, sens, cache_map, args, engine, qconfig_for, act_observers, max_steps=6,
         head="fp32"):
    """Roda os passos 1 e 2 uma vez por modelo e guarda o resultado. Devolve a lista de passos
    [(unidades em FP32, modulos em FP32, modelo INT8, distorcao)]."""
    key = (args.dataset_name, getattr(args, "_seed", -1), name, head)
    dyn = head == "dyn" and name == "mobilenetv4_conv_small"
    suffix = "_dyn" if head == "dyn" else ""
    if key in _CACHE:
        return _CACHE[key]
    _CACHE.clear()                       # um modelo por vez: libera os INT8 do modelo anterior
    qc = qconfig_for("pc", engine)
    f_ref = _features(fp32, sens, cache_map, args)
    ctx = dict(dataset=args.dataset_name, seed=getattr(args, "_seed", -1), backbone=name)

    if name not in F.FX_MODELS:
        from exp2_ptq_ablation import build_variant
        m0 = build_variant(fp32, name, "pc", calib, cache_map, args, engine)
        d0 = _distortion(f_ref, _features(m0, sens, cache_map, args))
        steps = [([], [], m0, d0)]
        _log(args, [dict(ctx, step=0, added="", fp32_units="", size_mb=round(F.model_size_mb(m0), 3),
                         distortion=d0)], "auto_steps.csv")
        print(f"  [auto] {name}: modelo eager, so a distorcao do INT8 por canal: {d0:.4f}")
        _CACHE[key] = steps
        return steps

    units = _units(fp32)
    order = [u for u, _ in units]
    mods = dict(units)

    # passo 1: sensibilidade por unidade (simulada)
    base = _prepared(fp32, qconfig_for("base", engine), calib, cache_map, args)
    owner = {}
    last = None
    for node in base.graph.nodes:
        if node.op != "call_module":
            continue
        t = str(node.target)
        if "activation_post_process" in t:
            owner[t] = _unit_of_module(last, units) if last else "stem"
        else:
            last = t
    obs = dict(act_observers(base))
    sens_rows, d_unit = [], {}
    for u in order:
        m = copy.deepcopy(base)
        for n, o in obs.items():
            if owner.get(n) == u:
                s, z = o.calculate_qparams()
                fq = _FQ(float(s.reshape(-1)[0]), int(z.reshape(-1)[0]), int(o.quant_min), int(o.quant_max))
            else:
                fq = nn.Identity()
            setattr(m, n, fq)
        d_unit[u] = _distortion(f_ref, _features(m.eval(), sens, cache_map, args))
        sens_rows.append(dict(ctx, unit=u, n_points=sum(1 for v in owner.values() if v == u),
                              distortion=d_unit[u]))
    if not suffix:
        _log(args, sens_rows, "auto_sensitivity.csv")
    rank = sorted(order, key=lambda u: -d_unit[u])
    print(f"  [auto] {name}: unidades mais sensiveis: " +
          ", ".join(f"{u} {d_unit[u]:.4f}" for u in rank[:4]))

    # passo 2: guloso com o INT8 real
    chosen, steps, step_rows = [], [], []

    def add_step(added):
        fm = [x for u in chosen for x in mods[u]]
        qm = _int8_with_fp32(fp32, qc, fm, calib, cache_map, args,
                             dyn_head_mods=mods["head"] if dyn and "head" in chosen else None)
        d = _distortion(f_ref, _features(qm, sens, cache_map, args))
        steps.append((list(chosen), fm, qm, d))
        step_rows.append(dict(ctx, step=len(steps) - 1, added="+".join(added), fp32_units="+".join(chosen),
                              size_mb=round(F.model_size_mb(qm), 3), distortion=d))
        print(f"  [auto{suffix}] {name} passo {len(steps) - 1}: FP32 = {'+'.join(chosen) or 'nada'} | "
              f"{F.model_size_mb(qm):.2f} MB | distorcao {d:.4f}")

    add_step([])
    for u in rank:
        if len(steps) > max_steps:
            break
        nxt = order[order.index(u) + 1] if order.index(u) + 1 < len(order) else None
        added = [x for x in (u, nxt) if x and x not in chosen]
        if not added:
            continue
        chosen.extend(added)
        chosen.sort(key=order.index)
        add_step(added)
    _log(args, step_rows, f"auto_steps{suffix}.csv")
    _CACHE[key] = steps
    return steps


class _FQ(nn.Module):
    def __init__(self, scale, zp, qmin, qmax):
        super().__init__()
        self.scale, self.zp, self.qmin, self.qmax = scale, zp, qmin, qmax

    def forward(self, x):
        return torch.fake_quantize_per_tensor_affine(x, self.scale, self.zp, self.qmin, self.qmax)


def pick(steps, tau):
    """Menor prefixo com distorcao <= tau (senao, o de menor distorcao)."""
    for s in steps:
        if s[3] <= tau:
            return s
    return min(steps, key=lambda s: s[3])

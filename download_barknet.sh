#!/usr/bin/env bash
# Baixa a BarkNet 1.0 do Zenodo (registro 11508014, licenca MIT, ~32 GB em 23 zips, um por especie).
#
# Uso:
#   bash download_barknet.sh [pasta_destino]          # padrao: ./barknet
#   SKIP_UNZIP=1 bash download_barknet.sh             # so baixa, nao descompacta
#   ONLY="BOJ EPN" bash download_barknet.sh           # baixa so algumas especies
#
# - Retoma downloads interrompidos (pode rodar de novo quantas vezes quiser).
# - Confere o MD5 de cada arquivo contra o informado pelo Zenodo.
# - Descompacta cada zip em <destino>/<CODIGO>/ e mantem o zip (apague depois, se quiser espaco).
# Precisa de: curl, python3, unzip (e md5sum, que ja vem no Linux).
# Espaco: ~32 GB para os zips + ~32 GB descompactados.

set -euo pipefail
RECORD=11508014
DEST=${1:-barknet}
API=${API:-"https://zenodo.org/api/records/${RECORD}"}
mkdir -p "$DEST/zips"
cd "$DEST"

for t in curl python3 unzip md5sum; do
    command -v "$t" >/dev/null || { echo "Falta o programa '$t'. Instale e rode de novo."; exit 1; }
done

echo "[info] lendo a lista de arquivos do Zenodo..."
curl -fsSL --retry 5 "$API" -o record.json
# lista: nome<TAB>tamanho<TAB>md5<TAB>url  (aceita o formato novo e o antigo da API do Zenodo)
python3 - > files.tsv <<'EOF'
import json
d = json.load(open("record.json"))
files = d.get("files") or d.get("entries") or []
if isinstance(files, dict):
    files = files.get("entries", [])
for f in files:
    name = f.get("key") or f.get("filename")
    size = f.get("size") or f.get("filesize") or 0
    md5 = (f.get("checksum") or "").replace("md5:", "")
    links = f.get("links", {})
    url = links.get("content") or links.get("download") or links.get("self")
    if not url or not url.endswith("/content"):
        url = f"https://zenodo.org/records/{d.get('id', d.get('recid'))}/files/{name}?download=1"
    print(f"{name}\t{size}\t{md5}\t{url}")
EOF
N=$(wc -l < files.tsv)
TOTAL=$(awk -F'\t' '{s+=$2} END {printf "%.1f", s/1e9}' files.tsv)
echo "[info] $N arquivos, $TOTAL GB"

# Os zips ja trazem uma pasta com o codigo da especie (BOP.zip -> BOP/...). Descompactando em BOP/
# isso vira BOP/BOP/. flatten sobe o conteudo de BOP/BOP para BOP/ e remove pastas vazias.
# Tambem corrige pastas descompactadas por versoes anteriores deste script.
flatten() {
    local d=$1
    if [[ -d "$d/$d" ]]; then
        find "$d/$d" -mindepth 1 -maxdepth 1 -exec mv -n -t "$d" {} +
        rmdir "$d/$d" 2>/dev/null || echo "  [aviso] $d/$d nao ficou vazia (nomes repetidos?), confira"
    fi
    find "$d" -mindepth 1 -type d -empty -delete
}

ok=0; fail=0
while IFS=$'\t' read -r name size md5 url; do
    code=${name%.zip}
    if [[ -n "${ONLY:-}" && "$name" == *.zip && " $ONLY " != *" $code "* ]]; then continue; fi
    out="zips/$name"
    [[ "$name" == *.zip ]] || out="$name"
    if [[ -f "$out" && -n "$md5" ]] && [[ "$(md5sum "$out" | cut -d' ' -f1)" == "$md5" ]]; then
        echo "[ok]   $name (ja baixado)"
    else
        echo "[baixando] $name ($(awk -v s="$size" 'BEGIN{printf "%.2f", s/1e9}') GB)"
        for attempt in 1 2 3 4 5; do
            if curl -fL --retry 5 --retry-delay 10 -C - -o "$out" "$url"; then break; fi
            echo "  tentativa $attempt falhou, tentando de novo em 30 s"; sleep 30
        done
        if [[ -n "$md5" && "$(md5sum "$out" | cut -d' ' -f1)" != "$md5" ]]; then
            echo "[ERRO] MD5 diferente em $name. Apague o arquivo e rode de novo."; fail=$((fail+1)); continue
        fi
    fi
    if [[ "$name" == *.zip && -z "${SKIP_UNZIP:-}" && ! -f "$code/.unzipped" ]]; then
        echo "  descompactando em $code/"
        mkdir -p "$code"
        unzip -q -o "$out" -d "$code"
        touch "$code/.unzipped"
    fi
    [[ "$name" == *.zip && -d "$code" ]] && flatten "$code"
    ok=$((ok+1))
done < files.tsv

echo
echo "[fim] $ok arquivos ok, $fail com erro. Pasta: $(pwd)"
[[ -f README.md ]] && { echo "----- README.md -----"; cat README.md; }
echo "Conteudo de exemplo:"; find . -maxdepth 3 -type f ! -path './zips/*' | head -5

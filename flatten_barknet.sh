#!/usr/bin/env bash
# Sobe as imagens das subpastas de cada especie da BarkNet para a pasta da especie.
# Ex.: ~/barknet/BOP/BOP/img.jpg -> ~/barknet/BOP/img.jpg
#
# Uso:
#   bash flatten_barknet.sh ~/barknet            # mostra o que vai fazer, sem mexer em nada
#   bash flatten_barknet.sh ~/barknet --apply    # faz de verdade
#
# - Entra em cada pasta de especie (BOJ, BOP, ...) e move para ela todos os arquivos que estao em
#   qualquer subpasta abaixo dela (em qualquer profundidade).
# - Nunca sobrescreve: se ja existir um arquivo com o mesmo nome na pasta da especie, deixa o
#   arquivo onde esta e avisa.
# - No fim, apaga as subpastas que ficaram vazias. As pastas zips/ e as de cada especie sao mantidas.

set -euo pipefail
ROOT=${1:?"informe a pasta da BarkNet, ex.: bash flatten_barknet.sh ~/barknet"}
APPLY=${2:-}
[[ -d "$ROOT" ]] || { echo "Pasta nao encontrada: $ROOT"; exit 1; }
[[ "$APPLY" == "--apply" ]] || echo "[simulacao] nada sera alterado. Rode com --apply para mover."

moved=0; conflicts=0
for sp in "$ROOT"/*/; do
    sp=${sp%/}
    name=$(basename "$sp")
    [[ "$name" == "zips" ]] && continue
    n=0
    while IFS= read -r -d '' f; do
        dest="$sp/$(basename "$f")"
        if [[ -e "$dest" ]]; then
            echo "  [conflito] $f (ja existe $dest)"; conflicts=$((conflicts+1)); continue
        fi
        [[ "$APPLY" == "--apply" ]] && mv -n "$f" "$dest"
        n=$((n+1))
    done < <(find "$sp" -mindepth 2 -type f ! -name '.unzipped' -print0)
    total=$(find "$sp" -maxdepth 1 -type f ! -name '.unzipped' | wc -l)
    if [[ "$APPLY" == "--apply" ]]; then
        find "$sp" -mindepth 1 -type d -empty -delete
        echo "$name: $n arquivos movidos, $total na pasta agora"
    else
        echo "$name: $n arquivos seriam movidos ($total ja estao na pasta)"
    fi
    moved=$((moved+n))
done
echo
echo "[fim] $moved arquivos $([[ "$APPLY" == "--apply" ]] && echo movidos || echo a mover), $conflicts conflitos."

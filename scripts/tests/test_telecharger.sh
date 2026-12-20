#!/usr/bin/env bash
# Tests de scripts/telecharger.sh contre un serveur local qui coupe les connexions (aucun accès réseau).
# Usage : bash scripts/tests/test_telecharger.sh
set -uo pipefail
ICI="$(cd "$(dirname "$0")" && pwd)"
AIDE="$ICI/../telecharger.sh"
W="$(mktemp -d)"
trap 'kill "$SERVEUR" 2>/dev/null; rm -rf "$W"' EXIT
mkdir -p "$W/fichiers" "$W/sortie"
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1 TELECHARGER_ESSAIS=10 TELECHARGER_PAUSE=0

python3 - "$W/fichiers" <<'PY'
import os, sys
d = sys.argv[1]
open(f"{d}/blob.bin", "wb").write(os.urandom(1_000_000))
open(f"{d}/t.parquet", "wb").write(b"PAR1" + os.urandom(1_000_000) + b"PAR1")   # seuls les marqueurs comptent ici
PY
SHA=$(python3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$W/fichiers/blob.bin")

python3 "$ICI/serveur_coupures.py" "$W/fichiers" 300000 "$W/port" "$W/requetes.log" &
SERVEUR=$!
for _ in $(seq 1 50); do [[ -s "$W/port" ]] && break; sleep 0.1; done
S="http://127.0.0.1:$(cat "$W/port")"

reussis=0; echecs=0
verifier() { if eval "$2"; then echo "ok     $1"; reussis=$((reussis + 1)); else echo "ÉCHEC  $1"; sed 's/^/       | /' "$W/out.txt"; echecs=$((echecs + 1)); fi; }
lancer() { (cd "$W/sortie" && bash -c "set -euo pipefail; source '$AIDE'; $1") > "$W/out.txt" 2>&1; echo $?; }
vider() { rm -rf "$W/sortie" && mkdir "$W/sortie" && : > "$W/requetes.log"; }
pareil() { cmp -s "$W/sortie/$1" "$W/fichiers/$1"; }
existe() { [[ -e "$W/sortie/$1" ]]; }
requetes() { wc -l < "$W/requetes.log" | tr -d ' '; }

vider; rc=$(lancer "telecharger $S/cut/blob.bin blob.bin $SHA 1000000")
verifier "coupures répétées : reprise jusqu'au bout, empreinte vérifiée" \
  '[[ $rc == 0 ]] && pareil blob.bin && ! existe blob.bin.part && [[ $(requetes) == 4 ]] && grep -q "bytes=900000-" "$W/requetes.log"'

vider; head -c 600000 "$W/fichiers/t.parquet" > "$W/sortie/t.parquet"; rc=$(lancer "telecharger $S/full/t.parquet t.parquet")
verifier "Parquet tronqué sous le nom final (ancien script) : détecté et repris" \
  '[[ $rc == 0 ]] && pareil t.parquet && grep -q "bytes=600000-" "$W/requetes.log"'

: > "$W/requetes.log"; rc=$(lancer "telecharger $S/full/t.parquet t.parquet")
verifier "fichier déjà complet : aucune requête" '[[ $rc == 0 ]] && [[ $(requetes) == 0 ]] && grep -q "^ok" "$W/out.txt"'

vider; cp "$W/fichiers/blob.bin" "$W/sortie/blob.bin.part"; rc=$(lancer "telecharger $S/full/blob.bin blob.bin")
verifier ".part déjà complet (arrêt avant le renommage) : réponse 416 acceptée" \
  '[[ $rc == 0 ]] && pareil blob.bin && ! existe blob.bin.part'

vider; rc=$(lancer "telecharger $S/full/absent.bin absent.bin; echo suite")
verifier "404 : arrêt après 3 tentatives, script interrompu (set -e), rien d'écrit" \
  '[[ $rc == 1 ]] && [[ $(requetes) == 3 ]] && ! existe absent.bin && ! grep -q suite "$W/out.txt"'

vider; head -c 400000 "$W/fichiers/blob.bin" > "$W/sortie/blob.bin.part"; rc=$(lancer "telecharger $S/norange/blob.bin blob.bin $SHA")
verifier "serveur sans reprise : .part effacé puis téléchargement complet" \
  '[[ $rc == 0 ]] && pareil blob.bin && grep -q "code curl 33" "$W/out.txt"'

vider; rc=$(lancer "telecharger $S/full/blob.bin blob.bin $(printf '0%.0s' $(seq 1 64))")
verifier "empreinte fausse : échec, fichier supprimé" '[[ $rc == 1 ]] && ! existe blob.bin && ! existe blob.bin.part'

vider; rc=$(lancer "telecharger $S/full/blob.bin blob.bin '' 999999")
verifier "taille inattendue : échec, fichier supprimé" '[[ $rc == 1 ]] && ! existe blob.bin && ! existe blob.bin.part'

vider; rc=$(lancer "TELECHARGER_ESSAIS=2 telecharger $S/cut/blob.bin blob.bin '' 1000000")
verifier "essais épuisés : octets reçus gardés dans .part, invitation à relancer" \
  '[[ $rc == 1 ]] && [[ $(wc -c < "$W/sortie/blob.bin.part" | tr -d " ") == 600000 ]] && ! existe blob.bin && grep -q "relance la même commande" "$W/out.txt"'
rc=$(lancer "telecharger $S/full/blob.bin blob.bin '' 1000000")
verifier "relance : reprise à 600 000 octets, fichier complet" \
  '[[ $rc == 0 ]] && pareil blob.bin && grep -q "bytes=600000-" "$W/requetes.log"'

echo "$reussis réussis, $echecs échoués"
[[ $echecs == 0 ]]

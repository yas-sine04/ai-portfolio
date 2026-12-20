# Téléchargement robuste, commun aux scripts du portfolio. À sourcer :
#   source "<racine du dépôt>/scripts/telecharger.sh"
#
# telecharger URL DESTINATION [SHA256] [TAILLE_EN_OCTETS]
#   - écrit dans DESTINATION.part, puis renomme : DESTINATION n'existe que complet ;
#   - si la connexion coupe, reprend là où elle s'est arrêtée (curl -C -), jusqu'à TELECHARGER_ESSAIS
#     tentatives (30 par défaut, TELECHARGER_PAUSE secondes entre deux, 5 par défaut) ; une tentative
#     bloquée (moins de 1 ko/s pendant 60 s) est relancée ;
#   - vérifie la taille et l'empreinte SHA-256 quand elles sont données, et la fin des fichiers Parquet ;
#   - un fichier déjà présent mais tronqué (laissé par une ancienne version des scripts) est repris,
#     pas utilisé.
# Compatible avec le bash 3.2 de macOS.

taille_fichier() { if [[ -f "$1" ]]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }

empreinte_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# Vrai si le fichier paraît complet : non vide, de la taille attendue si elle est connue,
# et terminé par le marqueur « PAR1 » s'il s'agit d'un Parquet.
fichier_complet() { # fichier [taille]
  [[ -s "$1" ]] || return 1
  if [[ -n "${2:-}" && "$(taille_fichier "$1")" != "$2" ]]; then return 1; fi
  if [[ "$1" == *.parquet || "$1" == *.parquet.part ]] && [[ "$(tail -c 4 "$1" | tr -d '\0')" != "PAR1" ]]; then
    return 1
  fi
  return 0
}

telecharger() { # url destination [sha256] [taille]
  local url="$1" dest="$2" sha="${3:-}" size="${4:-}" part="$2.part"
  local essais="${TELECHARGER_ESSAIS:-30}" pause="${TELECHARGER_PAUSE:-5}" essai=1 code barre="--silent"
  if [[ -s "$dest" ]]; then
    if fichier_complet "$dest" "$size"; then echo "ok   $dest"; return 0; fi
    echo "incomplet ($(taille_fichier "$dest") octets) : reprise de $dest" >&2
    mv -f "$dest" "$part"
  fi
  echo "get  $dest"
  if [[ -t 2 ]]; then barre="--progress-bar"; fi
  while :; do
    code=0
    curl -fL -C - "$barre" --show-error --connect-timeout 30 --speed-limit 1024 --speed-time 60 \
      "$url" -o "$part" || code=$?
    if (( code == 0 )); then break; fi
    # 33 : le serveur refuse la reprise ; on repart de zéro à la tentative suivante.
    if (( code == 33 )); then rm -f "$part"; fi
    # 22 : erreur HTTP (404, 403...), le plus souvent définitive : trois tentatives suffisent.
    if (( essai >= essais )) || { (( code == 22 )) && (( essai >= 3 )); }; then
      echo "Échec du téléchargement de $url (code curl $code, $essai tentatives)." >&2
      if [[ -s "$part" ]]; then
        echo "Les $(taille_fichier "$part") octets reçus sont gardés : relance la même commande pour reprendre." >&2
      fi
      return 1
    fi
    essai=$((essai + 1))
    echo "Connexion interrompue (code curl $code, $(taille_fichier "$part") octets reçus) :" \
      "reprise dans $pause s, tentative $essai/$essais" >&2
    sleep "$pause"
  done
  if ! fichier_complet "$part" "$size"; then
    echo "Fichier reçu incomplet ou invalide ($(taille_fichier "$part") octets) : supprimé." \
      "Relance la commande." >&2
    rm -f "$part"
    return 1
  fi
  if [[ -n "$sha" ]]; then
    echo "     vérification de l'empreinte SHA-256..."
    if [[ "$(empreinte_sha256 "$part")" != "$sha" ]]; then
      echo "Empreinte SHA-256 incorrecte : fichier supprimé. Relance la commande." >&2
      rm -f "$part"
      return 1
    fi
  fi
  mv -f "$part" "$dest"
  return 0
}

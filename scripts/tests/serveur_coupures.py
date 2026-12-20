"""Serveur HTTP de test pour test_telecharger.sh.

Sert les fichiers d'un dossier sous trois préfixes :
  /full/<fichier>     réponse normale, reprise (Range: bytes=N-) acceptée ;
  /cut/<fichier>      coupe la connexion après COUPURE octets à chaque requête (reprise acceptée) ;
  /norange/<fichier>  ignore Range et renvoie tout le fichier (serveur sans reprise).
Un fichier absent donne 404. Chaque requête est notée (chemin et en-tête Range) dans le journal.
Usage : python serveur_coupures.py DOSSIER COUPURE FICHIER_PORT JOURNAL  (le port choisi est écrit dans FICHIER_PORT)
"""
import re
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DOSSIER, COUPURE, FICHIER_PORT, JOURNAL = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])


class Gestionnaire(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _reponse(self, code, entetes, corps=b""):
        self.send_response(code)
        for nom, valeur in entetes.items():
            self.send_header(nom, valeur)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        return corps

    def do_GET(self):
        plage = self.headers.get("Range", "")
        with JOURNAL.open("a") as f:
            f.write(f"{self.path} {plage}\n")
        m = re.fullmatch(r"/(full|cut|norange)/([\w.-]+)", self.path)
        if not m or not (DOSSIER / m.group(2)).is_file():
            self.wfile.write(self._reponse(404, {}, b"absent"))
            return
        mode, donnees = m.group(1), (DOSSIER / m.group(2)).read_bytes()
        debut, r = 0, re.fullmatch(r"bytes=(\d+)-", plage)
        if r and mode != "norange":
            debut = int(r.group(1))
            if debut >= len(donnees):
                self._reponse(416, {"Content-Range": f"bytes */{len(donnees)}"})
                return
            corps = self._reponse(206, {"Content-Range": f"bytes {debut}-{len(donnees) - 1}/{len(donnees)}"},
                                  donnees[debut:])
        else:
            corps = self._reponse(200, {"Accept-Ranges": "bytes"}, donnees)
        if mode == "cut" and len(corps) > COUPURE:
            self.wfile.write(corps[:COUPURE])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()
            return
        try:
            self.wfile.write(corps)
        except (BrokenPipeError, ConnectionResetError):
            pass  # curl raccroche de lui-même quand le serveur refuse la reprise (code 33) : attendu


serveur = ThreadingHTTPServer(("127.0.0.1", 0), Gestionnaire)
FICHIER_PORT.write_text(str(serveur.server_address[1]))
serveur.serve_forever()

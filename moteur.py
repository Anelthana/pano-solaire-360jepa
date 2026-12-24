"""Calcul des features sur le meilleur matériel disponible.

- carte NVIDIA : PyTorch (bfloat16, ou float32 si la carte ne le gère pas) ;
- autre carte graphique sous Windows (AMD, Intel) : ONNX Runtime avec DirectML ;
- sinon : processeur.

Jamais de float16 : les activations de ces modèles dépassent 65 504 et le résultat devient invalide.
"""
import os

import numpy as np

from commun import COUCHES, POIDS, charger_encodeur, features_patchs, nb_threads, preparer

NB_JETONS_SPECIAUX = 5  # 1 jeton de classe + 4 registres


def choisir_appareil(demande="auto"):
    """« cuda », « directml » ou « cpu »."""
    if demande != "auto":
        return demande
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "directml" if carte_directml() else "cpu"


def carte_directml():
    """Nom de la carte graphique vue par DirectML, ou None."""
    try:
        import onnxruntime as ort
        for e in ort.get_ep_devices():
            if e.ep_name == "DmlExecutionProvider" and e.device.type == ort.OrtHardwareDeviceType.GPU:
                return e.device.metadata.get("Description", "carte graphique")
    except (ImportError, AttributeError):
        pass
    return None


class Moteur:
    """Encodeur prêt à l'emploi : image RGB uint8 -> features (H/16, W/16, 1024) en float32."""

    def __init__(self, nom, hauteur, couches=COUCHES, appareil="auto"):
        self.nom, self.hauteur = nom, hauteur
        self.appareil = choisir_appareil(appareil)
        if self.appareil == "directml":
            self.session = _session_directml(nom, hauteur, couches)
            self.materiel = carte_directml()
            return
        import torch
        self.torch = torch
        torch.set_num_threads(nb_threads())
        self.type = torch.float32
        if self.appareil == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
            self.type = torch.bfloat16
        self.modele = charger_encodeur(nom, self.appareil, couches).to(self.type)
        self.materiel = torch.cuda.get_device_name(0) if self.appareil == "cuda" else None

    def __call__(self, img_rgb):
        x = preparer(img_rgb, self.hauteur)
        h, w = self.hauteur // 16, self.hauteur // 8
        if self.appareil == "directml":
            return self.session.run(None, {"x": x.numpy()})[0].reshape(h, w, -1)
        with self.torch.inference_mode():
            f = features_patchs(self.modele, x.to(self.appareil, self.type))
            return f[0].permute(1, 2, 0).float().cpu().numpy()


def _session_directml(nom, hauteur, couches):
    import onnxruntime as ort
    chemin = POIDS / "onnx" / f"{nom}_{hauteur}_{couches}.onnx"
    if not chemin.exists():
        print(f"  conversion de {nom} pour la carte graphique (une seule fois)...", flush=True)
        exporter_onnx(nom, hauteur, couches, chemin)
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False  # exigé par DirectML
    opt.log_severity_level = 3
    s = ort.InferenceSession(str(chemin), opt, providers=["DmlExecutionProvider"])
    if s.get_providers()[0] != "DmlExecutionProvider":  # ONNX Runtime se replie sans erreur sur le processeur
        raise RuntimeError("DirectML a refusé le modèle ; relance avec --appareil cpu")
    return s


def exporter_onnx(nom, hauteur, couches, chemin):
    import onnx
    import torch

    class Patchs(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(pixel_values=x).last_hidden_state[:, NB_JETONS_SPECIAUX:]

    chemin.parent.mkdir(parents=True, exist_ok=True)
    provisoire = chemin.with_name(chemin.stem + "_provisoire.onnx")
    poids = chemin.name + ".data"
    modele = Patchs(charger_encodeur(nom, "cpu", couches)).eval()
    with torch.no_grad():
        prog = torch.onnx.export(modele, (torch.zeros(1, 3, hauteur, 2 * hauteur),), dynamo=True,
                                 opset_version=18, input_names=["x"], output_names=["f"], verbose=False)
    prog.save(str(provisoire), external_data=True)
    os.replace(str(provisoire) + ".data", chemin.parent / poids)
    m = onnx.load(str(provisoire), load_external_data=False)
    for t in m.graph.initializer:
        for e in t.external_data:
            if e.key == "location":
                e.value = poids
    _retirer_reshape_inutiles(m)
    onnx.save(m, str(chemin))
    provisoire.unlink()


def _retirer_reshape_inutiles(m):
    """DirectML refuse les Reshape qui ne changent pas la forme : on les retire du graphe."""
    import onnx
    g = onnx.shape_inference.infer_shapes(m).graph
    formes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*g.value_info, *g.input, *g.output]}
    renommes, gardes = {}, []
    for n in m.graph.node:
        for i, x in enumerate(n.input):
            n.input[i] = renommes.get(x, x)
        if n.op_type == "Reshape":
            for a in [a for a in n.attribute if a.name == "allowzero"]:
                n.attribute.remove(a)
            if formes.get(n.input[0]) and formes.get(n.input[0]) == formes.get(n.output[0]):
                renommes[n.output[0]] = n.input[0]
                continue
        gardes.append(n)
    del m.graph.node[:]
    m.graph.node.extend(gardes)

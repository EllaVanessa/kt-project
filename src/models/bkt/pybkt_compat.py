"""Import de pyBKT 1.4.3 compatible avec les versions récentes de scikit-learn et numpy.

pyBKT 1.4.3 (dernière version publiée) a deux incompatibilités, corrigées ici sans
modifier le paquet installé :

1. scikit-learn >= 1.8 : à l'import, pyBKT appelle toutes les fonctions de sklearn dont
   le nom finit par _loss, _score ou _error avec des listes factices, et ne rattrape que
   TypeError. La fonction privée _log_loss lève AttributeError : l'import plante.
   -> on convertit ces erreurs en TypeError le temps de l'import, puis on
      restaure sklearn.

2. numpy >= 2.4, version pur Python seulement : EM_fit range la log-vraisemblance
   (un tableau 1x1) dans une case numérique, ce que numpy refuse désormais.
   -> on enveloppe EM_fit.run pour qu'il renvoie un nombre au lieu du tableau 1x1.
   La version compilée (C++), installée depuis les sources, n'a pas ce défaut et
   n'est pas modifiée.

Version compilée recommandée (environ 60 fois plus rapide), à installer une fois par
session Colab, puis redémarrer la session :
  pip install -q --no-build-isolation --no-binary pyBKT --force-reinstall --no-deps pyBKT==1.4.3
Sans --no-build-isolation, la compilation échoue en silence et pip installe la version
pur Python. Les deux versions ne donnent pas exactement les mêmes paramètres (seuil
de convergence différent) : toute l'équipe doit utiliser la même. La ligne affichée à
l'import indique laquelle est active.

Usage (depuis la racine du dépôt) : from src.models.bkt.pybkt_compat import Model
"""
import re

import numpy as np
import sklearn
import sklearn.metrics as skm

PATTERN = re.compile(r"_loss$|_score$|_error$")    # même filtre que pyBKT


def _as_type_error(func):
    """Enveloppe : toute erreur levée pendant le sondage de pyBKT devient TypeError."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except TypeError:
            raise
        except Exception as exc:                    # ex. AttributeError de _log_loss
            raise TypeError(str(exc)) from exc
    return wrapper


def _import_model():
    """Importe pyBKT.models.Model en protégeant le sondage des métriques (point 1)."""
    patched = []
    for mod in (skm._regression, skm._classification):   # modules sondés par pyBKT
        for name in dir(mod):
            func = getattr(mod, name)
            if PATTERN.search(name) and callable(func):
                patched.append((mod, name, func))
                setattr(mod, name, _as_type_error(func))
    try:
        from pyBKT.models import Model                     # le sondage a lieu ici
    finally:
        for mod, name, func in patched:                    # sklearn redevient intact
            setattr(mod, name, func)
    return Model


def _patch_em_fit():
    """Fait renvoyer à EM_fit.run une log-vraisemblance scalaire (point 2).

    Renvoie True si pyBKT tourne en version compilée (C++), False sinon.
    """
    from pyBKT.fit import EM_fit
    if not hasattr(EM_fit, "run"):              # version compilée : rien à corriger
        return True
    if getattr(EM_fit.run, "_kt_patched", False):          # déjà corrigé : rien à faire
        return False
    original_run = EM_fit.run

    def run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        # tableau 1x1 -> nombre ; EM_fit appelle `run` par son nom global, donc ce
        # remplacement est bien celui utilisé à chaque itération de l'algorithme EM
        result["total_loglike"] = float(np.asarray(result["total_loglike"]).ravel()[0])
        return result

    run._kt_patched = True
    EM_fit.run = run
    return False


Model = _import_model()
COMPILED = _patch_em_fit()                                 # True : version C++ (rapide)
print(f"pyBKT prêt ({'compilé C++' if COMPILED else 'pur Python, lent'} ; "
      f"numpy {np.__version__}, scikit-learn {sklearn.__version__})")

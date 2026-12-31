import sys, os, json, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np

def save(name, obj):
    def f(o):
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(f"{ROOT}/results/{name}.json", "w"), default=f, indent=1)
    print("saved", name)

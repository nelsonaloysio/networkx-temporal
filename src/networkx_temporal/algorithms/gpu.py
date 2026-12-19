from os import environ

_NX_GPU_AUTOCONFIG = environ.get("NX_GPU_AUTOCONFIG", "0").lower() in ("1", "true")
_NX_CUGRAPH_AUTOCONFIG = environ.get("NX_CUGRAPH_AUTOCONFIG", "0").lower() in ("1", "true")

"""Bind the native-logit check to the independently reconstructed terminal rays."""
from fiber_dose_terminal import OUTPUT, validate

INPUTS = (OUTPUT, "evidence/fiber_dose_manifest.json", "evidence/fiber_dose_rays_qwen.npz",
          "evidence/fiber_dose_rays_smol.npz", "evidence/fiber_dose_qwen.npz", "evidence/fiber_dose_smol.npz")


def values(root):
    record=validate(root)
    models=record["models"]
    result={
        "DOSE_RAY_LOGITS":f"{sum(m['logits_checked'] for m in models.values()):,}",
        "DOSE_RAY_TOTAL":f"{sum(m['rays'] for m in models.values()):,}",
        "DOSE_RAY_TOLERANCE":f"{record['max_abs_tolerance_nats']:g}",
    }
    for key,m in models.items():
        prefix="DOSE_RAY_"+key.upper()
        result[prefix+"_ERROR"]=f"{m['max_abs_logit_error']:.7f}"
        result[prefix+"_LOGITS"]=f"{m['logits_checked']:,}"
        result[prefix+"_RAYS"]=f"{m['rays']:,}"
    return result

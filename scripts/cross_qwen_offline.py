"""Scope the shared offline launcher to the fixed Qwen reference and its probe."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"cross_anchor", "qualify"}
    raise SystemExit(offline.main())

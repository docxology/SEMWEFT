"""Run the independent full-forward hook audit of the trained decoder interventions."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"causal_seed_audit"}
    raise SystemExit(offline.main())

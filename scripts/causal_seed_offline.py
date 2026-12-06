"""Launch real seed interventions inside the bounded research sandbox."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"causal_seeds", "qualify"}
    raise SystemExit(offline.main())

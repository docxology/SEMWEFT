"""Dispatch only the weight experiment and its sandbox control."""
import offline

if __name__=="__main__":
    offline.MODULES={"weight_experiment","qualify"}
    raise SystemExit(offline.main())

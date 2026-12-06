"""Launch the paired transfer-panel evaluation using the project's offline sandbox."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"transfer_checkpoint_score", "qualify"}
    raise SystemExit(offline.main())

"""Explicit child-process entry point. Import/startup never executes a cloud operation."""

import argparse
import json
import signal
from pathlib import Path

from raven.studio.experiments import Session, load_config, sanitize
from raven.studio.modal_service import ModalCLI, execute, readiness


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "deploy", "run", "stop"))
    parser.add_argument("config")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--approval")
    args = parser.parse_args(argv)
    log = []
    driver = None
    result = {"state": "Failed"}
    config = None

    def report(message):
        print(json.dumps({"event": "progress", "message": sanitize(message)}), flush=True)

    def interrupted(signum, frame):
        if driver:
            driver.cancel()
        raise InterruptedError("Local wait cancelled; remote outcome requires reconciliation")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        config = load_config(args.config)
        if config.config_sha256 != args.sha256:
            raise ValueError("Configuration changed since review; reload and confirm again")
        driver = ModalCLI(config, log.append)
        if args.action == "check":
            report("Checking selected inputs and read-only Modal metadata; no deployment/inference")
            result = {"state": "Ready", "readiness": readiness(config, args.workspace, driver)}
            if (
                result["readiness"].get("error")
                or not result["readiness"]["local"]["inputs_valid"]
                or not result["readiness"]["local"]["execution_dependencies_valid"]
            ):
                result["state"] = "Blocked"
        else:
            from raven.evaluation.inputs import strict_json

            approval = strict_json(Path(args.approval).read_bytes()) if args.approval else {}
            result = execute(args.action, config, args.workspace, approval, driver, report)
    except Exception as exc:  # noqa: BLE001 -- No credential-bearing exception details from external APIs.
        result = {
            "state": "Uncertain" if isinstance(exc, InterruptedError) else "Failed",
            "error": type(exc).__name__,
            "message": sanitize(str(exc)),
        }
    result["log"] = sanitize("\n".join(log))
    if config is not None and args.action != "check" and Session(config).path.is_dir():
        import uuid

        Session(config).record(f"event-{uuid.uuid4().hex}.json", result)
    print(json.dumps({"event": "result", "result": result}, allow_nan=False), flush=True)
    return 0 if result["state"] in ("Ready", "Deployed", "Completed", "Stopped") else 1


if __name__ == "__main__":
    raise SystemExit(main())

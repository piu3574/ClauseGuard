import asyncio
import os
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def get_server_target(environ=None):
    """Use the hosting-assigned PORT, otherwise keep the local dev default."""
    environ = os.environ if environ is None else environ
    assigned_port = environ.get("PORT")
    if assigned_port is not None:
        try:
            port = int(assigned_port)
        except (TypeError, ValueError) as exc:
            raise ValueError("PORT must be an integer between 1 and 65535.") from exc
        if not 1 <= port <= 65535:
            raise ValueError("PORT must be an integer between 1 and 65535.")
        return "0.0.0.0", port

    local_port = environ.get("CLAUSEGUARD_PORT", "8002")
    try:
        port = int(local_port)
    except (TypeError, ValueError) as exc:
        raise ValueError("CLAUSEGUARD_PORT must be an integer between 1 and 65535.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("CLAUSEGUARD_PORT must be an integer between 1 and 65535.")
    return "127.0.0.1", port


if __name__ == "__main__":
    import uvicorn

    host, port = get_server_target()
    uvicorn.run("app.main:app", host=host, port=port, reload=False)

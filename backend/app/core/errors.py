from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

PROBLEMS = {
    400: ("BAD_REQUEST", "Invalid request."),
    409: ("CONFLICT", "Request conflicts with current state."),
    422: ("INVALID_PAYLOAD", "Payload validation failed."),
    503: ("DEPENDENCY_UNAVAILABLE", "A scoring dependency is unavailable."),
}


def problem(status: int, **extra: object) -> JSONResponse:
    code, message = PROBLEMS[status]
    return JSONResponse({"status": status, "code": code, "message": message, **extra}, status_code=status)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if any(error["type"] == "json_invalid" for error in errors):
            return problem(400)
        return problem(
            422,
            field_errors=[
                {"field": ".".join(map(str, error["loc"][1:])) or "body", "message": error["type"]} for error in errors
            ],
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        if exc.status_code == 422:
            return problem(422, field_errors=[{"field": "body", "message": "invalid_payload"}])
        if exc.status_code == 503 and exc.detail == "SCHEMA_HASH_MISMATCH":
            return problem(503, code="SCHEMA_HASH_MISMATCH", message="Model feature schema hash mismatch.")
        if exc.status_code in PROBLEMS:
            return problem(exc.status_code)
        return JSONResponse(
            {"status": exc.status_code, "code": "HTTP_ERROR", "message": "Request failed."},
            status_code=exc.status_code,
            headers=exc.headers,
        )

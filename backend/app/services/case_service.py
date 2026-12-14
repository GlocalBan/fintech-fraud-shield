from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select, update

from backend.app.db.models import FraudPrediction, ReviewCase
from backend.app.services.model_service import transition


def describe(case, reasons):
    return {
        "case_id": str(case.id),
        "transaction_id": str(case.transaction_id),
        "state": case.state,
        "version": case.version,
        "top_reasons": reasons,
    }


def cases():
    return select(ReviewCase, FraudPrediction.top_reasons).join(
        FraudPrediction, FraudPrediction.transaction_id == ReviewCase.transaction_id
    )


async def page_cases(session, page, limit):
    query = (
        cases()
        .order_by(ReviewCase.created_at.desc(), ReviewCase.id.desc())
        .offset((page - 1) * limit)
        .limit(min(limit, 100))
    )
    items = [describe(case, reasons) for case, reasons in (await session.execute(query)).all()]
    return {"items": items, "page": page, "limit": limit}


async def resolve(session, case_id, event, expected):
    try:
        key = UUID(case_id)
    except ValueError:
        raise HTTPException(409) from None
    row = (await session.execute(cases().where(ReviewCase.id == key))).one_or_none()
    if row is None or row[0].version != expected:
        raise HTTPException(409)
    case, reasons = row
    target = transition("review-case-state", case.state, event)
    result = await session.execute(
        update(ReviewCase)
        .where(ReviewCase.id == key, ReviewCase.version == expected)
        .values(state=target, version=ReviewCase.version + 1)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        raise HTTPException(409)
    return {**describe(case, reasons), "version": expected + 1, "state": target}

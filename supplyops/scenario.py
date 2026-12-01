"""The demo morning: a seeded network plus an inbox of supplier emails that reference its real POs."""
from __future__ import annotations

from .world import World, make_world


def make_inbox(world: World) -> list[dict]:
    inbound = [i | {"wh": w} for w, wh in world.warehouses.items() for i in wh.inbound]
    late = next(i for i in inbound if i["source"] == "FAC-B")
    cancelled = next(i for i in inbound if i["po"] != late["po"])
    return [
        {"id": "em-001", "from": "ops@desertcopack.example", "subject": f"RE: {late['po']} ship date",
         "body": f"Hi team, quick heads up on {late['po'].replace('-', ' #')} ({late['sku']}). We had a "
                 f"film supplier issue on the line, so this one is running about 6 days behind. "
                 f"Rest of the order book is fine. Sorry for the trouble. - Marisol"},
        {"id": "em-002", "from": "planning@desertcopack.example", "subject": "Line 2 maintenance",
         "body": "Hello, Line 2 at our Phoenix plant goes down for scheduled maintenance. Expect overall "
                 "capacity to be down 40% for the next 3 weeks. We will prioritise confirmed POs."},
        {"id": "em-003", "from": "accounts@midwestcoman.example", "subject": "2027 pricing",
         "body": "Due to whey and packaging costs, Midwest Co-Man pricing increases 4.5% on all SKUs "
                 "effective with new POs. Existing POs are honoured at current pricing."},
        {"id": "em-004", "from": "cs@midwestcoman.example", "subject": f"Cancellation {cancelled['po']}",
         "body": f"Per your buyer's request we have cancelled PO {cancelled['po'].split('-')[1]} "
                 f"({cancelled['sku']}). No charges apply."},
        {"id": "em-005", "from": "sales@desertcopack.example", "subject": "following up",
         "body": "Hey, can we get on a call this week about volumes for next quarter? Some numbers "
                 "might move, will confirm later."},
    ]


def demo(seed: int = 7) -> tuple[World, list[dict]]:
    w = make_world(seed)
    return w, make_inbox(w)

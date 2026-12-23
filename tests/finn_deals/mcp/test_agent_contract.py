"""What an agent relies on: the published schemas, area lookup and usable errors."""

import asyncio
import json

import pytest

from finn_deals.mcp import tools
from finn_deals.mcp.client import FinnListingClient
from finn_deals.mcp.server import mcp
from finn_deals.scraping.finn import FinnAPI, SearchResult


def area(label, value, *children):
    return {
        "name": "location",
        "value": value,
        "display_name": label,
        "hits": 1,
        "filter_items": children,
    }


AREAS = [
    area("Rogaland", "0.1", area("Stavanger", "1.1.1"), area("Sandnes", "1.1.2")),
    area("Innlandet", "0.2", area("Våler (Innlandet)", "1.2.1")),
    area("Østfold", "0.3", area("Våler (Østfold)", "1.3.1")),
]


class AreaClient(FinnAPI):
    def __init__(self):
        self.calls = []

    def search(self, query, page=1, **params):
        self.calls.append((query, params))
        selected = [
            {"parameters": [{"parameter_name": k, "parameter_value": v}]}
            for k, v in params.items()
        ]
        # The displayed place is a neighbourhood that does not contain "Stavanger".
        listing = self._build_listing(
            {
                "id": 1,
                "heading": "Stol",
                "location": "Hafrsfjord",
                "price": {"amount": 500, "currency_code": "NOK"},
            }
        )
        return SearchResult(
            [listing],
            1,
            page,
            1,
            True,
            {"selected_filters": selected},
            {"filters": [{"name": "location", "filter_items": AREAS}]},
        )

    def get_item(self, ad_id):
        return {"ad_id": ad_id, "title": "Stol"}


@pytest.fixture
def client(monkeypatch):
    fake = AreaClient()
    monkeypatch.setattr(tools, "_client", fake)
    return fake


@pytest.mark.parametrize("tool", [tools.finn_search, tools.finn_find_deals])
def test_place_name_searches_the_whole_area_and_keeps_neighbourhoods(client, tool):
    payload = json.loads(asyncio.run(tool("stol", location=" stavanger ")))
    assert payload["count"] == 1
    assert client.calls[1][1]["location"] == "1.1.1"
    assert payload["filters"]["location"] == "Rogaland > Stavanger"
    assert payload["filters"]["finn_filters"] == {"location": "1.1.1"}


@pytest.mark.parametrize(
    "location, message",
    [
        ("Våler", r"Innlandet > Våler \(Innlandet\) = 1.2.1; Østfold"),
        ("Hafrsfjord", "Use the municipality or county"),
    ],
)
def test_unclear_place_explains_the_next_step(client, location, message):
    with pytest.raises(ValueError, match=message):
        asyncio.run(tools.finn_search("stol", location=location))
    assert len(client.calls) == 1


def test_place_name_and_area_code_together_are_rejected(client):
    with pytest.raises(ValueError, match="not both"):
        asyncio.run(
            tools.finn_search(
                "stol", location="Sandnes", finn_filters={"location": "1.1.1"}
            )
        )


def test_name_used_as_filter_code_points_to_discovery_without_a_request(client):
    with pytest.raises(ValueError, match="finn_discover_filters with text='Apple'"):
        asyncio.run(tools.finn_search("iphone", finn_filters={"brand": "Apple"}))
    assert not client.calls


def test_shortlist_defaults_skip_placeholder_prices(client):
    asyncio.run(tools.finn_find_deals("stol"))
    _, params = client.calls[0]
    assert params["price_from"] == 11 and params["sort"] == "RELEVANCE"


def test_missing_ad_is_explained():
    class Gone:
        status_code = 404

    api = FinnListingClient()
    api.session.get = lambda *args, **kwargs: Gone()
    with pytest.raises(ValueError, match="sold or removed"):
        api.get_item("1")


def test_numeric_ad_ids_work_through_the_server(client):
    (content,) = asyncio.run(mcp.call_tool("finn_get_listing", {"ad_id": 123}))
    assert json.loads(content.text)["ad_id"] == "123"
    (content,) = asyncio.run(
        mcp.call_tool("finn_compare_listings", {"ad_ids": [123, "123", "456"]})
    )
    assert [row["ad_id"] for row in json.loads(content.text)["listings"]] == [
        "123",
        "456",
    ]


def test_every_tool_is_read_only_and_every_parameter_is_described():
    published = asyncio.run(mcp.list_tools())
    assert len(published) == 6
    for tool in published:
        assert tool.annotations.readOnlyHint, tool.name
        for name, schema in tool.inputSchema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name}"
    search = next(t for t in published if t.name == "finn_search").inputSchema
    pages = search["properties"]["max_pages"]
    assert (pages["minimum"], pages["maximum"]) == (1, 5)


import argparse
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from markdownify import markdownify
from playwright.sync_api import sync_playwright


URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"

OUTPUT = Path("data/tnau_schemes.md")


# STEP 1: Retrieve HTML using Playwright
def fetch_html(request_only=False):

    with sync_playwright() as p:

        # Alternative Playwright HTTP request method
        if request_only:

            proxy = (
                os.getenv("HTTPS_PROXY")
                or os.getenv("https_proxy")
            )

            options = (
                {"proxy": {"server": proxy}}
                if proxy else {}
            )

            context = p.request.new_context(**options)

            try:
                response = context.get(URL, timeout=60000)

                if not response.ok:
                    raise RuntimeError(
                        f"HTTP {response.status}"
                    )

                return response.text()

            finally:
                context.dispose()

        # Browser-based Playwright method
        browser = p.chromium.launch(headless=True)

        try:
            page = browser.new_page()

            # Skip unnecessary resources
            page.route(
                "**/*",
                lambda route: route.abort()
                if route.request.resource_type
                in {"image", "font", "media"}
                else route.continue_()
            )

            response = page.goto(
                URL,
                wait_until="domcontentloaded",
                timeout=60000
            )

            if response is None or not response.ok:
                raise RuntimeError(
                    "Unable to load TNAU page."
                )

            # Wait for state and central scheme sections
            page.locator("#sls").wait_for(
                state="attached"
            )

            page.locator("#cs").wait_for(
                state="attached"
            )

            return page.content()

        finally:
            browser.close()


# STEP 2: Identify direct table rows
def direct_rows(table):

    return [
        row for row in table.find_all("tr")
        if row.find_parent("table") is table
    ]


def row_text(row):

    return " ".join(
        " ".join(row.stripped_strings).split()
    )


# STEP 3: Convert table content to Markdown
def convert_row(row):

    cells = row.find_all(
        ["td", "th"],
        recursive=False
    )

    html = "".join(
        cell.decode_contents()
        for cell in cells
    )

    md = markdownify(
        html,
        heading_style="ATX",
        bullets="-",
        strip=["img"]
    )

    return re.sub(
        r"\n{3,}",
        "\n\n",
        md
    ).strip()


# STEP 4: Clean and classify the schemes
def clean_to_markdown(html):

    soup = BeautifulSoup(html, "html.parser")

    # Remove unnecessary HTML elements
    for tag in soup.select(
        "script, style, noscript, img, hr"
    ):
        tag.decompose()

    # Remove navigation links
    for link in soup.find_all("a"):

        if link.get_text(strip=True).lower() == "top":
            link.decompose()

    sections = {
        "Tamil Nadu": [],
        "Kerala": [],
        "Karnataka": [],
        "Central Schemes": []
    }

    # sls = State Level Schemes
    # cs = Central Schemes
    for anchor in ("sls", "cs"):

        marker = (
            soup.find(id=anchor)
            or soup.find("a", attrs={"name": anchor})
        )

        if marker is None:
            raise ValueError(
                f"Missing section anchor: {anchor}"
            )

        table = marker.find_parent("table")

        if table is None:
            raise ValueError(
                f"Missing schemes table: {anchor}"
            )

        current = (
            "Tamil Nadu"
            if anchor == "sls"
            else "Central Schemes"
        )

        for row in direct_rows(table):

            text = row_text(row)

            if not text or text in (
                "State Level Schemes",
                "Central Schemes"
            ):
                continue

            if anchor == "sls":

                for state in (
                    "Tamil Nadu",
                    "Kerala",
                    "Karnataka"
                ):

                    if (
                        text == state
                        or text.startswith(state + " ")
                    ):

                        current = state

                        # Remove duplicate state heading
                        for strong in row.find_all("strong"):

                            if strong.get_text(strip=True) == state:
                                strong.decompose()
                                break

                        break

            md = convert_row(row)

            if md:
                sections[current].append(md)

    # Validate all expected sections
    if any(not rows for rows in sections.values()):

        raise ValueError(
            "One or more expected sections are empty."
        )

    parts = [
        "# TNAU Agritech Portal – Agricultural Schemes",
        f"Source: {URL}",
        f"Retrieved UTC: {datetime.now(timezone.utc).isoformat()}",
        "Historical portal content; verify current benefits and eligibility."
    ]

    for name, rows in sections.items():

        parts.extend([
            f"## {name}",
            *rows
        ])

    return "\n\n".join(parts) + "\n"


# STEP 5: Save the Markdown file
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--request-only",
        action="store_true",
        help="Use Playwright HTTP API for this static page."
    )

    args = parser.parse_args()

    html = fetch_html(args.request_only)

    markdown = clean_to_markdown(html)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(
        markdown,
        encoding="utf-8"
    )

    print(f"Saved: {OUTPUT.resolve()}")
    print(f"Characters: {len(markdown):,}")
    print(f"Words: {len(markdown.split()):,}")


if __name__ == "__main__":
    main()

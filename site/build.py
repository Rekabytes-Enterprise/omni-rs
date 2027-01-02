#!/usr/bin/env python3
"""Builds the website: site/build.py OUT_FOLDER

The homepage is site/home.html.

To add an article, put one file in site/articles/. Its name becomes its address.
The file starts with title, intro, date and minutes, then a blank line, the card
picture (an <svg class="art">), a blank line and the text. The homepage, the
list of articles and "Read next" update by themselves, newest first.
"""
import datetime
import html
import pathlib
import re
import shutil
import sys

SITE = pathlib.Path(__file__).resolve().parent
ARROW = (
    '<svg class="go" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def load(path):
    head, art, text = path.read_text().split("\n\n", 2)
    article = dict(line.split(": ", 1) for line in head.splitlines())
    missing = {"title", "intro", "date", "minutes"} - article.keys()
    if missing or not art.startswith('<svg class="art"'):
        sys.exit(f"{path}: missing {', '.join(sorted(missing)) or 'the card picture'}")
    article.update(name=path.stem, art=art, text=text, day=datetime.date.fromisoformat(article["date"]))
    return article


def card(article, kind, heading, root):
    return (
        f'<a class="{kind}" href="{root}{article["name"]}/">{article["art"]}'
        f'<span class="ti"><{heading}>{article["title"]}</{heading}>{ARROW}</span></a>'
    )


def cards(articles, heading, root):
    return '<div class="cards">' + "".join(card(a, "card", heading, root) for a in articles) + "</div>"


def latest(a):
    return (
        f'<a class="post" href="{a["name"]}/">{a["art"]}<span><h3>{a["title"]}</h3>'
        f'<em>{a["day"]:%B %Y} · {a["minutes"]} min read</em></span>{ARROW}</a>'
    )


def listing(articles):
    page = (
        '<div class="home"><h1>Articles</h1><p class="lead">What I learn while building Omni, '
        "an engine that runs large AI models on a normal home PC.</p>" + card(articles[0], "big", "h2", "../")
    )
    return page + (cards(articles[1:], "h2", "../") if articles[1:] else "") + "</div>"


def full(article, articles):
    page = (
        f'<article>\n<h1>{article["title"]}</h1>\n<p class="lead">{article["intro"]}</p>\n'
        f'<p class="by"><b>rekabytes</b> &nbsp;·&nbsp; {article["day"]:%B %Y} &nbsp;·&nbsp; '
        f'{article["minutes"]} min read</p>\n{article["text"]}</article>'
    )
    others = [a for a in articles if a is not article][:2]
    if others:
        page += (
            '<section class="next"><div class="in"><div class="nh"><h2>Read next</h2><a href="../articles/">All articles</a></div>'
            + cards(others, "h3", "../") + "</div></section>"
        )
    return page


def plain(text):
    return html.escape(html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\xa0", " "))


def write(path, **parts):
    page = (SITE / "page.html").read_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(re.sub(r"\{(title|intro|type|root|class|main)\}", lambda m: parts[m[1]], page))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: site/build.py OUT_FOLDER")
    out = pathlib.Path(sys.argv[1])
    articles = sorted(map(load, (SITE / "articles").glob("*.html")), key=lambda a: (a["day"], a["name"]), reverse=True)
    home = (SITE / "home.html").read_text().replace("{latest}", latest(articles[0]))
    write(out / "index.html", title="Run a 35B AI model on your own PC", type="website", root="./", main=home,
          intro="Omni is a free engine that splits a large AI model between your graphics card, RAM and SSD. "
                "An 8 GB card is enough, with no cloud and no subscription.", **{"class": ' class="land"'})
    write(out / "articles" / "index.html", title="Articles", type="website", root="../", main=listing(articles),
          intro="What I learn while building Omni, an engine that runs large AI models on a normal home PC.", **{"class": ""})
    for a in articles:
        write(out / a["name"] / "index.html", title=plain(a["title"]), intro=plain(a["intro"]), type="article",
              root="../", main=full(a, articles), **{"class": ""})
    shutil.copy(SITE / "style.css", out)
    shutil.copytree(SITE / "font", out / "font", dirs_exist_ok=True)
    print(f"{len(articles)} article(s) in {out}")


if __name__ == "__main__":
    main()

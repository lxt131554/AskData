"""T043-060. Direct Python aggregation over base rows, no model or reference SQL."""
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP


def solve(db):
    def table(name):
        return {r[0]:dict(r) for r in db.execute("SELECT * FROM " + name)}

    track, album, artist, genre, media, staff, clients, invoices, playlists = map(
        table, "Track Album Artist Genre MediaType Employee Customer Invoice Playlist".split())
    membership, playlist_ids = defaultdict(set), defaultdict(set)
    for pid, tid in db.execute("SELECT * FROM PlaylistTrack"):
        membership[playlists[pid]["Name"]].add(tid)
        playlist_ids[tid].add(pid)

    def creator(tid):
        return album[track[tid]["AlbumId"]]["ArtistId"]

    def fmt(tid):
        return media[track[tid]["MediaTypeId"]]["Name"]

    size = defaultdict(list)
    for tid in membership["Classical"]:
        if track[tid]["Bytes"] is not None:
            size[fmt(tid)].append(track[tid]["Bytes"])
    titles, au, purple, metal, sold = set(), set(), set(), set(), set()
    sales, brazil, german, classical, canadian = (Counter() for _ in range(5))
    latin, reps, iron, usa, videos, unsold = (defaultdict(set) for _ in range(6))
    latest = {}
    for item in db.execute("SELECT * FROM InvoiceLine"):
        tid, iid, quantity = item["TrackId"], item["InvoiceId"], item["Quantity"]
        amount = Decimal(str(item["UnitPrice"])) * quantity
        sold.add(tid)
        inv = invoices[iid]
        cid, date = inv["CustomerId"], inv["InvoiceDate"][:10]
        country, rep = clients[cid]["Country"], clients[cid]["SupportRepId"]
        aid, creator_id = track[tid]["AlbumId"], creator(tid)
        title = album[aid]["Title"]
        style = genre[track[tid]["GenreId"]]["Name"]
        band = artist[creator_id]["Name"]
        if iid == 3:
            titles.add(title)
        if inv["BillingCountry"] == "Australia":
            au.update(playlist_ids[tid])
        if band == "Deep Purple":
            purple.add(cid)
        if date.startswith("2022-"):
            sales[creator_id] += amount
        if rep is not None:
            if style == "Latin":
                latin[rep].add(cid)
            reps[staff[rep]["LastName"]].add(creator_id)
            if fmt(tid) == "Protected MPEG-4 video file":
                videos[rep].add(iid)
            if tid in membership["Classical"]:
                classical[rep] += quantity
        if country == "Brazil":
            brazil[style] += quantity
        if tid in membership["Heavy Metal Classic"]:
            metal.add(cid)
        if country == "Germany":
            german[fmt(tid)] += quantity * track[tid]["Milliseconds"]
        if band == "U2":
            latest[aid] = max(latest.get(aid, ""), date)
        if band == "Iron Maiden":
            iron[style].add(aid)
        if country == "USA":
            usa[cid].add(style)
        if inv["BillingCountry"] == "Canada" and style == "Rock":
            canadian[title] += amount

    for tid in membership["Brazilian Music"] - sold:
        unsold[artist[creator(tid)]["Name"]].add(tid)

    def top(counter, n=3):
        return sorted(counter, key=lambda k:(-counter[k],k))[:n]

    def by_size(sets, n):
        return [[k,len(sets[k])] for k in top({k:len(v) for k,v in sets.items()},n)]

    def cents(value):
        return float(value.quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))

    def buyers(ids):
        return [[k,clients[k]["FirstName"],clients[k]["LastName"]] for k in sorted(ids)[:5]]

    recent = sorted(sorted(latest), key=latest.get, reverse=True)[:5]
    return {
        "T043": [[k,int((Decimal(sum(v))/len(v)).quantize(1,rounding=ROUND_HALF_UP))]
                 for k,v in sorted(size.items())],
        "T044": [[k,invoices[3]["InvoiceDate"]] for k in sorted(titles)],
        "T045": [[k,playlists[k]["Name"]] for k in sorted(au)],
        "T046": [[n] for n in sorted({artist[creator(t)]["Name"] for t in membership["Grunge"]})[:5]],
        "T047": [[len(purple)]],
        "T048": [[k,artist[k]["Name"],cents(sales[k])] for k in top(sales)],
        "T049": [[k,staff[k]["LastName"],len(latin[k])] for k in sorted(latin)],
        "T050": by_size(reps,2),
        "T051": [[k,brazil[k]] for k in top(brazil)],
        "T052": buyers(metal),
        "T053": [[k,german[k]] for k in sorted(german)],
        "T054": [[k,album[k]["Title"],latest[k]] for k in recent],
        "T055": [[k,len(v)] for k,v in sorted(iron.items()) if len(v)>=3],
        "T056": [[k,clients[k]["LastName"]] for k in sorted(usa) if {"Rock","Jazz"}<=usa[k]][:5],
        "T057": [[staff[k]["FirstName"],staff[k]["LastName"],len(videos[k])] for k in sorted(videos)],
        "T058": by_size(unsold,3),
        "T059": [[k,cents(canadian[k])] for k in top(canadian)],
        "T060": [[k,staff[k]["LastName"],classical[k]] for k in sorted(classical)],
    }


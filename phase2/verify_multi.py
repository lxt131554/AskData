"""T025–T042 的 Python 交叉核算。

输入为 phase2/test.jsonl 的英文题意和 Chinook 基表。仅用 SELECT * 读取基表，
关联、去重、分组、单位转换和排名都在 Python 完成。核算函数不读取标签、
参考查询或预测。此前审计接触过题库，此处是独立算法实现，不是盲审。
"""
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP


def solve(db):
    """接收只读 sqlite3.Connection，要求 row_factory 为 sqlite3.Row。"""
    def index(table):
        key = table + "Id"
        return {row[key]: row for row in db.execute("SELECT * FROM " + table)}

    artists = index("Artist")
    albums = index("Album")
    tracks = index("Track")
    genres = index("Genre")
    media = index("MediaType")
    playlists = index("Playlist")
    customers = index("Customer")
    employees = index("Employee")
    invoices = index("Invoice")

    # 目录与歌单允许重名。按 ID 保存实体，只在题目要求时以名称去重。
    album_tracks = defaultdict(set)
    genre_of = {}
    artist_of = {}
    format_of = {}
    for tid, track in tracks.items():
        aid = track["AlbumId"]
        if aid in albums:
            album_tracks[aid].add(tid)
            artist_of[tid] = albums[aid]["ArtistId"]
        if track["GenreId"] in genres:
            genre_of[tid] = genres[track["GenreId"]]["Name"]
        format_of[tid] = media[track["MediaTypeId"]]["Name"]

    by_playlist = defaultdict(set)
    by_artist = defaultdict(set)
    for link in db.execute("SELECT * FROM PlaylistTrack"):
        pid, tid = link["PlaylistId"], link["TrackId"]
        by_playlist[pid].add(tid)
        if tid in artist_of:
            by_artist[artist_of[tid]].add(pid)

    def playlist_tracks(name):
        return {tid for pid, group in by_playlist.items() if playlists[pid]["Name"] == name
                for tid in group}

    # 交易按发票明细计价。地址随题意分别取发票账单国家或客户居住国家。
    dates = {iid: datetime.fromisoformat(i["InvoiceDate"]) for iid, i in invoices.items()}
    staff_dates = defaultdict(list)
    for iid, inv in invoices.items():
        rep = customers[inv["CustomerId"]]["SupportRepId"]
        if rep in employees:
            staff_dates[rep].append(dates[iid])

    sold = set()
    revenue = defaultdict(Decimal)
    purchases = defaultdict(set)
    usa_2024 = set()
    paid = defaultdict(list)
    jazz_units = Counter()
    invoice_units = Counter()
    uk_buyers = set()
    for line in db.execute("SELECT * FROM InvoiceLine"):
        iid, tid = line["InvoiceId"], line["TrackId"]
        inv = invoices[iid]
        country, cid = inv["BillingCountry"], inv["CustomerId"]
        quantity = line["Quantity"]
        unit_price = Decimal(str(line["UnitPrice"]))
        sold.add(tid)
        purchases[cid].add(tid)
        invoice_units[iid] += quantity
        paid[format_of[tid]].append(unit_price)
        if tid in genre_of:
            revenue[genre_of[tid]] += quantity * unit_price
        if genre_of.get(tid) == "Jazz":
            jazz_units[country] += quantity
        if country == "USA" and dates[iid].year == 2024 and tracks[tid]["Bytes"] is not None:
            usa_2024.add(tid)
        if customers[cid]["Country"] == "United Kingdom" and tracks[tid]["Milliseconds"] > 6 * 60 * 1000:
            uk_buyers.add(cid)

    answers = {}
    acdc = [tid for tid, artist in artist_of.items() if artists[artist]["Name"] == "AC/DC"]
    acdc.sort(key=lambda tid: (-tracks[tid]["Milliseconds"], tid))
    answers["T025"] = [[tracks[t]["Name"], tracks[t]["Milliseconds"]] for t in acdc[:5]]

    opera = {albums[aid]["Title"] for aid, tids in album_tracks.items()
             if any(genre_of.get(t) == "Opera" for t in tids)}
    answers["T026"] = [[title] for title in sorted(opera)]
    answers["T027"] = [[pid, playlists[pid]["Name"]] for pid in sorted(by_playlist)
                       if any(tracks[t]["Name"] == "Balls to the Wall" for t in by_playlist[pid])]

    # T028 用成交单价乘件数，先按流派汇总，再按美分四舍五入、排名。
    rounded = {g: value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for g, value in revenue.items()}
    top = sorted(rounded, key=lambda g: (-rounded[g], g))[:3]
    answers["T028"] = [[g, float(rounded[g])] for g in top]
    answers["T029"] = [[employees[e]["LastName"], min(staff_dates[e]).date().isoformat()]
                       for e in sorted(staff_dates)]
    buyers = sorted(purchases, key=lambda c: (-len(purchases[c]), c))[:3]
    answers["T030"] = [[c, customers[c]["FirstName"], customers[c]["LastName"], len(purchases[c])]
                       for c in buyers]
    answers["T031"] = [[len({g for tid, g in genre_of.items() if format_of[tid] == "MPEG audio file"})]]
    largest = sorted(usa_2024, key=lambda t: (-tracks[t]["Bytes"], t))[:1]
    answers["T032"] = [[t, tracks[t]["Name"], tracks[t]["Bytes"]] for t in largest]
    answers["T033"] = [[len(playlist_tracks("Brazilian Music") - sold)]]

    # T034 “up to five”按五条专辑与格式的组合解释。若按五张专辑解释，行数可能更多。
    multi = []
    for aid in sorted(album_tracks):
        formats = {format_of[t] for t in album_tracks[aid]}
        if len(formats) > 1:
            multi.extend([aid, albums[aid]["Title"], fmt] for fmt in sorted(formats))
    answers["T034"] = multi[:5]
    answers["T035"] = [[aid, albums[aid]["Title"]] for aid in sorted(album_tracks)
                       if album_tracks[aid].isdisjoint(sold)][:5]
    answers["T036"] = [[fmt, float(max(paid[fmt]))] for fmt in sorted(paid)]
    answers["T037"] = [[artist, artists[artist]["Name"], len(by_artist[artist])]
                       for artist in sorted(by_artist) if len(by_artist[artist]) >= 5][:5]
    countries = sorted(jazz_units, key=lambda c: (-jazz_units[c], c))[:4]
    answers["T038"] = [[c, jazz_units[c]] for c in countries]
    longest = {}
    for tid in playlist_tracks("Heavy Metal Classic"):
        if tid in genre_of:
            genre = genre_of[tid]
            longest[genre] = max(longest.get(genre, 0), tracks[tid]["Milliseconds"])
    answers["T039"] = [[g, longest[g]] for g in sorted(longest)]

    # 先选总件数最多的发票（同件数选较小编号），再查支持员工。无支持人时返回空。
    answers["T040"] = []
    if invoice_units:
        best = min(invoice_units, key=lambda i: (-invoice_units[i], i))
        rep = customers[invoices[best]["CustomerId"]]["SupportRepId"]
        if rep in employees:
            employee = employees[rep]
            answers["T040"] = [[employee["FirstName"], employee["LastName"], best, invoice_units[best]]]

    def catalogue(name):
        return {genre_of[t] for t, artist in artist_of.items()
                if artists[artist]["Name"] == name and t in genre_of}

    answers["T041"] = [[g] for g in sorted(catalogue("Metallica") & catalogue("Black Sabbath"))]
    answers["T042"] = [[len(uk_buyers)]]
    return answers

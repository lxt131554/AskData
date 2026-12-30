"""P0 T001–T024 交叉核对。依据 phase2/test.jsonl 的英文题干独立编写。

只从项目公开 Chinook 库读取整表，关联、过滤、排序与聚合均在 Python 完成。
调用者提供只读 sqlite3.Connection，row_factory 为 sqlite3.Row。此处不载入模型
轨迹、参考 SQL 或标注。结果仅用于算法交叉核对，不代表人工复核或语义等价。

口径
* 业务日期取原库日历日期。金额先用十进制还原，再加总、比较和按需舍入。
* 数字舍入遇半向上。并列排序按题干给定的第二关键字，字符串默认按码点排序。
* 缺失值按 None 判断。销售件数累计 Quantity，价格分别取商品目录或发票明细。
"""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction


def _money(value):
    return Decimal(str(value))


def _cent(value):
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _names(people):
    return [[first, last] for first, last in sorted(people, key=lambda p: (p[1], p[0]))]


def solve(db):
    """Return one ordered list of row lists per question."""
    invoices = list(db.execute("SELECT * FROM Invoice"))
    customers = {r["CustomerId"]: r for r in db.execute("SELECT * FROM Customer")}
    tracks = {r["TrackId"]: r for r in db.execute("SELECT * FROM Track")}
    employees = {r["EmployeeId"]: r for r in db.execute("SELECT * FROM Employee")}
    albums = {r["AlbumId"]: r for r in db.execute("SELECT * FROM Album")}
    lines = list(db.execute("SELECT * FROM InvoiceLine"))
    playlists = {r["PlaylistId"]: r["Name"] for r in db.execute("SELECT * FROM Playlist")}
    genres = {r["GenreId"]: r["Name"] for r in db.execute("SELECT * FROM Genre")}
    artists = {r["ArtistId"]: r["Name"] for r in db.execute("SELECT * FROM Artist")}
    media = {r["MediaTypeId"]: r["Name"] for r in db.execute("SELECT * FROM MediaType")}
    members = defaultdict(set)
    for r in db.execute("SELECT * FROM PlaylistTrack"):
        members[r["PlaylistId"]].add(r["TrackId"])

    out = {}
    dates = {r["InvoiceId"]: date.fromisoformat(r["InvoiceDate"][:10]) for r in invoices}
    out["T001"] = [[min(dates.values()).isoformat(), max(dates.values()).isoformat()]]

    countries = Counter(c["Country"] for c in customers.values())
    top = sorted(countries, key=lambda name: (-countries[name], name))[:5]
    out["T002"] = [[name, countries[name]] for name in top]

    durations = [t["Milliseconds"] for t in tracks.values() if t["Composer"] is None]
    out["T003"] = [[_cent(Decimal(sum(durations)) / (1000 * len(durations)))]]

    out["T004"] = _names((e["FirstName"], e["LastName"]) for e in employees.values()
                         if e["ReportsTo"] is None)
    out["T005"] = [[i, albums[i]["Title"]] for i in sorted(albums)
                   if "best of" in albums[i]["Title"].casefold()][:4]

    units = Counter()
    for line in lines:
        units[line["TrackId"]] += line["Quantity"]
    out["T006"] = [[i, units[i]] for i in sorted(units, key=lambda i: (-units[i], i))[:5]]
    out["T007"] = [[len(members[5] & members[11])]]

    totals = [_money(inv["Total"]) for inv in invoices]
    mean = sum(totals) / len(totals)
    out["T008"] = [[sum(value > mean for value in totals)]]
    out["T009"] = [[name] for name in sorted(genres.values()) if "/" in name]

    by_state = defaultdict(list)
    spending = defaultdict(Decimal)
    for inv in invoices:
        total = _money(inv["Total"])
        spending[inv["CustomerId"]] += total
        if inv["BillingCountry"] == "USA" and inv["BillingState"] is not None:
            by_state[inv["BillingState"]].append(total)
    out["T010"] = [[state, float(max(values))] for state, values in sorted(by_state.items())
                   if len(values) >= 10]
    out["T011"] = [[sum(c["Phone"] is not None and c["Fax"] is None for c in customers.values())]]

    titles = Counter(t["Name"] for t in tracks.values())
    out["T012"] = [[name, titles[name]] for name in sorted(titles, key=lambda s: (-titles[s], s))
                   if titles[name] >= 3][:5]
    out["T013"] = [[i, playlists[i]] for i in sorted(playlists) if not members[i]]

    # T014 取客户居住国，消费额包含所有账单；T019 另按发票账单国筛选。
    canada = [i for i, c in customers.items() if c["Country"] == "Canada"]
    out["T014"] = [[customers[i]["FirstName"], customers[i]["LastName"], _cent(spending[i])]
                   for i in sorted(canada, key=lambda i: (-spending[i], i))[:5]]
    out["T015"] = [[artists[a["ArtistId"]]] for a in albums.values()
                   if a["Title"] == "Balls to the Wall"]

    by_genre = defaultdict(list)
    album_ms = Counter()
    credit_status = defaultdict(set)
    for t in tracks.values():
        by_genre[t["GenreId"]].append(t["Milliseconds"])
        album_ms[t["AlbumId"]] += t["Milliseconds"]
        credit_status[t["AlbumId"]].add(t["Composer"] is not None)
    # T016 先按未舍入的精确分数排序，展示才舍入。
    means = {g: Fraction(sum(values), len(values)) for g, values in by_genre.items() if g in genres}
    top = sorted(means, key=lambda g: (-means[g], genres[g]))[:3]
    out["T016"] = [[genres[g], int(means[g] + Fraction(1, 2))] for g in top]
    out["T017"] = [[len(tracks.keys() - units.keys())]]
    out["T018"] = [[i, albums[i]["Title"], album_ms[i]] for i in sorted(albums)
                   if album_ms[i] > 2 * 60 * 60 * 1000][:4]

    brazil = {inv["InvoiceId"] for inv in invoices if inv["BillingCountry"] == "Brazil"
              and date(2023, 1, 1) <= dates[inv["InvoiceId"]] < date(2023, 7, 1)}
    out["T019"] = [[sum(line["Quantity"] for line in lines if line["InvoiceId"] in brazil)]]
    reps = {c["SupportRepId"] for c in customers.values() if c["Country"] == "India"}
    out["T020"] = _names({(employees[i]["FirstName"], employees[i]["LastName"])
                          for i in reps if i in employees})
    out["T021"] = [[sum(media.get(t["MediaTypeId"]) == "Protected AAC audio file"
                        and _money(t["UnitPrice"]) < 1 for t in tracks.values())]]
    out["T022"] = [[tracks[line["TrackId"]]["Name"], line["UnitPrice"], line["Quantity"]]
                   for line in sorted(lines, key=lambda r: r["InvoiceLineId"]) if line["InvoiceId"] == 2]
    out["T023"] = [[sum(credit_status[i] == {False, True} for i in albums)]]

    # T024 只需单张发票超过 10，不看公司或客户的累计消费。
    companies = {customers[inv["CustomerId"]]["Company"] for inv in invoices if _money(inv["Total"]) > 10}
    out["T024"] = [[name] for name in sorted(companies - {None})[:5]]
    return out

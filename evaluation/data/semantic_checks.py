"""Independent spot checks. Use Python grouping on raw tables, without joins or gold SQL."""
from collections import Counter, defaultdict
from decimal import Decimal


def check_answers(db, cases):
    by_id = {case["id"]: case["expected"] for case in cases}
    verified = []

    def check(uid, rows):
        if rows != by_id[uid]:
            raise ValueError((uid, "independent reference differs", rows, by_id[uid]))
        verified.append(uid)

    def index(table):
        cur = db.execute(f"SELECT * FROM {table}")
        keys = [d[0] for d in cur.description]
        return {row[0]: dict(zip(keys, row)) for row in cur}

    tracks, albums, artists, genres, playlists = map(index, ("Track", "Album", "Artist", "Genre", "Playlist"))
    invoices, customers, employees = map(index, ("Invoice", "Customer", "Employee"))
    items = list(index("InvoiceLine").values())
    members = defaultdict(set)
    for playlist, track in db.execute("SELECT PlaylistId, TrackId FROM PlaylistTrack"):
        members[playlist].add(track)

    def playlist_tracks(name):
        return set().union(*(members[p] for p, row in playlists.items() if row["Name"] == name))

    artist_by_track = {k: artists[albums[t["AlbumId"]]["ArtistId"]]["Name"] for k, t in tracks.items()}
    genre_by_track = {k: genres[t["GenreId"]]["Name"] for k, t in tracks.items()}
    purchased = {item["TrackId"] for item in items}
    dates = [inv["InvoiceDate"][:10] for inv in invoices.values()]

    hires = Counter(staff["HireDate"][:4] for staff in employees.values())
    check("D001", [[year, hires[year]] for year in sorted(hires)])
    prices = Counter(row["UnitPrice"] for row in tracks.values())
    check("D002", [[price, prices[price]] for price in sorted(prices)])
    check("D012", [[len(set(artists) - {album["ArtistId"] for album in albums.values()})]])
    check("D020", [[sum(x["Quantity"] for x in items if artist_by_track[x["TrackId"]] == "Queen")]])
    check("T001", [[min(dates), max(dates)]])
    check("T007", [[len(members[5] & members[11])]])
    check("T013", [[p, playlists[p]["Name"]] for p in sorted(playlists) if not members[p]])
    check("T017", [[len(set(tracks) - purchased)]])
    brazil = {k for k, row in invoices.items() if row["BillingCountry"] == "Brazil"
              and row["InvoiceDate"][:7] in {f"2023-{m:02d}" for m in range(1, 7)}}
    check("T019", [[sum(x["Quantity"] for x in items if x["InvoiceId"] in brazil)]])
    acdc = sorted((k for k, v in artist_by_track.items() if v == "AC/DC"),
                  key=lambda k: (-tracks[k]["Milliseconds"], k))
    check("T025", [[tracks[k]["Name"], tracks[k]["Milliseconds"]] for k in acdc[:5]])
    check("T033", [[len(playlist_tracks("Brazilian Music") - purchased)]])

    revenue, jazz, reps = Counter(), Counter(), Counter()
    buyers, favs, rep_artists = set(), defaultdict(set), defaultdict(set)
    classical = playlist_tracks("Classical")
    for line in items:
        track, copies = line["TrackId"], line["Quantity"]
        genre = genre_by_track[track]
        invoice = invoices[line["InvoiceId"]]
        buyer = invoice["CustomerId"]
        rep = customers[buyer]["SupportRepId"]
        revenue[genre] += copies * Decimal(str(line["UnitPrice"]))
        if genre == "Jazz":
            jazz[invoice["BillingCountry"]] += copies
        if artist_by_track[track] == "Deep Purple":
            buyers.add(buyer)
        if customers[buyer]["Country"] == "USA":
            favs[buyer].add(genre)
        if track in classical:
            reps[rep] += copies
        rep_artists[employees[rep]["LastName"]].add(albums[tracks[track]["AlbumId"]]["ArtistId"])

    check("T028", [[g, float(revenue[g])] for g in sorted(revenue, key=lambda k: (-revenue[k], k))[:3]])
    check("T038", [[c, jazz[c]] for c in sorted(jazz, key=lambda k: (-jazz[k], k))[:4]])
    check("T047", [[len(buyers)]])
    names = sorted(rep_artists, key=lambda k: (-len(rep_artists[k]), k))
    check("T050", [[name, len(rep_artists[name])] for name in names[:2]])
    qualifying = [k for k in sorted(favs) if {"Jazz", "Rock"} <= favs[k]]
    check("T056", [[k, customers[k]["LastName"]] for k in qualifying[:5]])
    check("T060", [[k, employees[k]["LastName"], reps[k]] for k in sorted(reps)])
    return sorted(verified)

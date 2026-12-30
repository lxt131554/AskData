-- D001 How many employees started work in each calendar year? Return year as text and headcount, earliest year first.
SELECT strftime('%Y', HireDate) AS yr, COUNT(*) FROM Employee GROUP BY yr ORDER BY yr;

-- D002 For each catalogue unit price, show the price and the number of tracks, cheapest first.
SELECT UnitPrice, COUNT(*) FROM Track GROUP BY UnitPrice ORDER BY UnitPrice;

-- D003 What were the three highest grossing months in 2024? Use invoice totals and show YYYY-MM and sales to two decimals, highest sales first and earlier month first for ties.
SELECT strftime('%Y-%m', InvoiceDate) AS month, ROUND(SUM(Total), 2) AS sales
FROM Invoice WHERE InvoiceDate >= '2024-01-01' AND InvoiceDate < '2025-01-01'
GROUP BY month ORDER BY sales DESC, month LIMIT 3;

-- D004 How many artist names start with the word The followed by a space, ignoring case?
SELECT COUNT(*) FROM Artist WHERE Name LIKE 'The %';

-- D005 How many customer profiles have a null company?
SELECT COUNT(*) FROM Customer WHERE Company IS NULL;

-- D006 Which playlist names occur more than once? Give name and number of playlists, sorted by name.
SELECT Name, COUNT(*) FROM Playlist GROUP BY Name HAVING COUNT(*) > 1 ORDER BY Name;

-- D007 Give the track ID, title and duration in milliseconds of the shortest Jazz track. In a tie take the lowest track ID.
SELECT t.TrackId, t.Name, t.Milliseconds FROM Track t JOIN Genre g ON g.GenreId = t.GenreId
WHERE g.Name = 'Jazz' ORDER BY t.Milliseconds, t.TrackId LIMIT 1;

-- D008 How many albums are credited to Led Zeppelin?
SELECT COUNT(*) FROM Album a JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name = 'Led Zeppelin';

-- D009 Which five invoices with at least ten line items were issued first? Give invoice ID, timestamp and line count in date order, then by ID.
SELECT i.InvoiceId, i.InvoiceDate, COUNT(*) FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
GROUP BY i.InvoiceId, i.InvoiceDate HAVING COUNT(*) >= 10 ORDER BY i.InvoiceDate, i.InvoiceId LIMIT 5;

-- D010 For every employee with assigned customers, show the staff ID, surname and number of assigned customers. Sort by surname then staff ID.
SELECT e.EmployeeId, e.LastName, COUNT(*) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
GROUP BY e.EmployeeId, e.LastName ORDER BY e.LastName, e.EmployeeId;

-- D011 How much storage in bytes do tracks take up for each media format? List the format name and sum of bytes, largest first and then by name.
SELECT m.Name, SUM(t.Bytes) AS storage FROM MediaType m JOIN Track t ON t.MediaTypeId = m.MediaTypeId
GROUP BY m.Name ORDER BY storage DESC, m.Name;

-- D012 How many artists have no albums in the catalogue?
SELECT COUNT(*) FROM Artist r WHERE NOT EXISTS (SELECT 1 FROM Album a WHERE a.ArtistId = r.ArtistId);

-- D013 How many Iron Maiden tracks run longer than five minutes?
SELECT COUNT(*) FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId JOIN Track t ON t.AlbumId = a.AlbumId
WHERE r.Name = 'Iron Maiden' AND t.Milliseconds > 300000;

-- D014 Which formats are used for Classical tracks? Show each distinct media type name alphabetically.
SELECT DISTINCT m.Name FROM MediaType m JOIN Track t ON t.MediaTypeId = m.MediaTypeId
JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Classical' ORDER BY m.Name;

-- D015 What is the combined running time in milliseconds of the Grunge playlist?
SELECT SUM(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId WHERE p.Name = 'Grunge';

-- D016 What was the very first track billed in Germany? Return its title and the invoice number, breaking date ties by invoice number then invoice line ID, lowest first.
SELECT t.Name, i.InvoiceId FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId WHERE i.BillingCountry = 'Germany'
ORDER BY i.InvoiceDate, i.InvoiceId, l.InvoiceLineId LIMIT 1;

-- D017 How many different albums by title have customers living in France purchased?
SELECT COUNT(DISTINCT a.Title) FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Album a ON a.AlbumId = t.AlbumId WHERE c.Country = 'France';

-- D018 Rank buyers by their lifetime spending on Metal tracks. Give the top four customer IDs, surnames and amounts to two decimals, highest first, breaking ties by lower ID.
SELECT c.CustomerId, c.LastName, ROUND(SUM(l.Quantity * l.UnitPrice), 2) AS spent
FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Metal'
GROUP BY c.CustomerId, c.LastName ORDER BY spent DESC, c.CustomerId LIMIT 4;

-- D019 For support reps whose customers were billed in 2023, show employee ID, first name and the sum of those invoice totals rounded to cents. Sort by employee ID.
SELECT e.EmployeeId, e.FirstName, ROUND(SUM(i.Total), 2) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId WHERE i.InvoiceDate >= '2023-01-01' AND i.InvoiceDate < '2024-01-01'
GROUP BY e.EmployeeId, e.FirstName ORDER BY e.EmployeeId;

-- D020 How many copies of tracks by Queen have been sold overall?
SELECT SUM(l.Quantity) FROM InvoiceLine l JOIN Track t ON t.TrackId = l.TrackId
JOIN Album a ON a.AlbumId = t.AlbumId JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name = 'Queen';

-- D021 Which three playlists contain the most Rock tracks? Give playlist ID, name and count, descending by count and then by ascending playlist ID.
SELECT p.PlaylistId, p.Name, COUNT(*) AS n FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Rock'
GROUP BY p.PlaylistId, p.Name ORDER BY n DESC, p.PlaylistId LIMIT 3;

-- D022 Which albums had at least ten different tracks sold? Show up to five album IDs, titles and distinct track counts in ascending album ID order.
SELECT a.AlbumId, a.Title, COUNT(DISTINCT l.TrackId) AS n FROM Album a JOIN Track t ON t.AlbumId = a.AlbumId
JOIN InvoiceLine l ON l.TrackId = t.TrackId GROUP BY a.AlbumId, a.Title HAVING COUNT(DISTINCT l.TrackId) >= 10
ORDER BY a.AlbumId LIMIT 5;

-- D023 List each media format that sold Blues tracks and how many units it sold. Return format name and total quantity, ordered by format name.
SELECT m.Name, SUM(l.Quantity) FROM MediaType m JOIN Track t ON t.MediaTypeId = m.MediaTypeId
JOIN Genre g ON g.GenreId = t.GenreId JOIN InvoiceLine l ON l.TrackId = t.TrackId
WHERE g.Name = 'Blues' GROUP BY m.Name ORDER BY m.Name;

-- D024 How many different track titles did customers assigned to Jane Peacock buy in 2022?
SELECT COUNT(DISTINCT t.Name) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId WHERE e.FirstName = 'Jane' AND e.LastName = 'Peacock'
AND i.InvoiceDate >= '2022-01-01' AND i.InvoiceDate < '2023-01-01';

-- T001 What are the earliest and latest invoice dates? Give just the two calendar dates in YYYY-MM-DD format.
SELECT DATE(MIN(InvoiceDate)), DATE(MAX(InvoiceDate)) FROM Invoice;

-- T002 Which five customer countries have the most registered accounts? Return country and headcount, largest groups first, with alphabetical country as the tie breaker.
SELECT Country, COUNT(*) AS n FROM Customer GROUP BY Country ORDER BY n DESC, Country LIMIT 5;

-- T003 What is the average length in seconds of tracks without a composer credit (null composer)? Round to two decimals.
SELECT ROUND(AVG(Milliseconds) / 1000.0, 2) FROM Track WHERE Composer IS NULL;

-- T004 List the first and last names of employees who have no manager, sorted by surname and then first name.
SELECT FirstName, LastName FROM Employee WHERE ReportsTo IS NULL ORDER BY LastName, FirstName;

-- T005 Show the IDs and titles of the first four albums containing 'Best Of' in the title, ignoring case and sorting by album ID.
SELECT AlbumId, Title FROM Album WHERE Title LIKE '%Best Of%' ORDER BY AlbumId LIMIT 4;

-- T006 Which track IDs have the most units sold? Give the top five with units sold, descending by quantity then ascending by track ID.
SELECT TrackId, SUM(Quantity) AS units FROM InvoiceLine GROUP BY TrackId ORDER BY units DESC, TrackId LIMIT 5;

-- T007 How many different tracks belong to both playlist 5 and playlist 11?
SELECT COUNT(DISTINCT TrackId) FROM PlaylistTrack WHERE PlaylistId = 5
AND TrackId IN (SELECT TrackId FROM PlaylistTrack WHERE PlaylistId = 11);

-- T008 How many invoices had a total above the average of all invoices?
SELECT COUNT(*) FROM Invoice WHERE Total > (SELECT AVG(Total) FROM Invoice);

-- T009 Which genres have a slash in their name? Return just the genre names in alphabetical order.
SELECT Name FROM Genre WHERE Name LIKE '%/%' ORDER BY Name;

-- T010 For each US billing state with at least ten invoices, give the state code and the highest individual invoice total, ordered by state code.
SELECT BillingState, MAX(Total) FROM Invoice WHERE BillingCountry = 'USA' AND BillingState IS NOT NULL
GROUP BY BillingState HAVING COUNT(*) >= 10 ORDER BY BillingState;

-- T011 How many customers list a phone number but no fax number? Count non-null phone and null fax fields.
SELECT COUNT(*) FROM Customer WHERE Phone IS NOT NULL AND Fax IS NULL;

-- T012 Show titles shared by at least three different tracks. Give the five most frequent such titles and their counts, most frequent first, then by title.
SELECT Name, COUNT(*) AS n FROM Track GROUP BY Name HAVING COUNT(*) >= 3 ORDER BY n DESC, Name LIMIT 5;

-- T013 Display the IDs and names of empty playlists in ascending ID order.
SELECT p.PlaylistId, p.Name FROM Playlist p LEFT JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
WHERE x.TrackId IS NULL ORDER BY p.PlaylistId;

-- T014 Which five customers living in Canada spent the most, based on all their invoices? Give first name, last name and total to the nearest cent, highest first, with ties broken by smaller customer ID.
SELECT c.FirstName, c.LastName, ROUND(SUM(i.Total), 2) AS spent
FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId WHERE c.Country = 'Canada'
GROUP BY c.CustomerId, c.FirstName, c.LastName ORDER BY spent DESC, c.CustomerId LIMIT 5;

-- T015 What is the name of the artist credited on the album 'Balls to the Wall'?
SELECT r.Name FROM Album a JOIN Artist r ON r.ArtistId = a.ArtistId WHERE a.Title = 'Balls to the Wall';

-- T016 Which three genres have the longest average track duration? Give genre name and average milliseconds rounded to a whole number. Sort by exact average descending, then by name.
SELECT g.Name, ROUND(AVG(t.Milliseconds)) FROM Genre g JOIN Track t ON t.GenreId = g.GenreId
GROUP BY g.Name ORDER BY AVG(t.Milliseconds) DESC, g.Name LIMIT 3;

-- T017 How many tracks have never been billed to anyone?
SELECT COUNT(*) FROM Track t WHERE NOT EXISTS (SELECT 1 FROM InvoiceLine l WHERE l.TrackId = t.TrackId);

-- T018 Which albums have a total playing time over two hours? Show the first four IDs and titles by album ID, plus their total milliseconds.
SELECT a.AlbumId, a.Title, SUM(t.Milliseconds) FROM Album a JOIN Track t ON t.AlbumId = a.AlbumId
GROUP BY a.AlbumId, a.Title HAVING SUM(t.Milliseconds) > 7200000 ORDER BY a.AlbumId LIMIT 4;

-- T019 How many units were sold on invoices billed to Brazil in the first half of 2023?
SELECT SUM(l.Quantity) FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
WHERE i.BillingCountry = 'Brazil' AND i.InvoiceDate >= '2023-01-01' AND i.InvoiceDate < '2023-07-01';

-- T020 Which support representatives handle accounts in India? Give each distinct first and last name pair sorted by last name, then first name.
SELECT DISTINCT e.FirstName, e.LastName FROM Customer c JOIN Employee e ON e.EmployeeId = c.SupportRepId
WHERE c.Country = 'India' ORDER BY e.LastName, e.FirstName;

-- T021 How many tracks in the 'Protected AAC audio file' format cost less than one dollar in the catalogue?
SELECT COUNT(*) FROM Track t JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
WHERE m.Name = 'Protected AAC audio file' AND t.UnitPrice < 1;

-- T022 In order of invoice line ID, give the title, price paid per unit and quantity for each item on invoice 2.
SELECT t.Name, l.UnitPrice, l.Quantity FROM InvoiceLine l JOIN Track t ON t.TrackId = l.TrackId
WHERE l.InvoiceId = 2 ORDER BY l.InvoiceLineId;

-- T023 How many albums have at least one track with a null composer and at least one with a non-null composer? Only count albums that exist in the album catalogue.
SELECT COUNT(*) FROM Album a WHERE EXISTS (SELECT 1 FROM Track t WHERE t.AlbumId = a.AlbumId AND t.Composer IS NULL)
AND EXISTS (SELECT 1 FROM Track t WHERE t.AlbumId = a.AlbumId AND t.Composer IS NOT NULL);

-- T024 Which customer companies have at least one invoice above ten dollars? List up to five distinct non-null company names alphabetically.
SELECT DISTINCT c.Company FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
WHERE c.Company IS NOT NULL AND i.Total > 10 ORDER BY c.Company LIMIT 5;

-- T025 Give me the five longest songs by AC/DC. Show title and duration in milliseconds from longest to shortest, preferring smaller track IDs on ties.
SELECT t.Name, t.Milliseconds FROM Track t JOIN Album a ON a.AlbumId = t.AlbumId
JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name = 'AC/DC'
ORDER BY t.Milliseconds DESC, t.TrackId LIMIT 5;

-- T026 What album titles contain at least one track classified as Opera? Show each title once, alphabetically.
SELECT DISTINCT a.Title FROM Album a JOIN Track t ON t.AlbumId = a.AlbumId
JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Opera' ORDER BY a.Title;

-- T027 Which playlists contain the track titled 'Balls to the Wall'? Give playlist ID and name for each match, ordered by ID, without duplicate playlists.
SELECT DISTINCT p.PlaylistId, p.Name FROM Track t JOIN PlaylistTrack x ON x.TrackId = t.TrackId
JOIN Playlist p ON p.PlaylistId = x.PlaylistId WHERE t.Name = 'Balls to the Wall' ORDER BY p.PlaylistId;

-- T028 Give me the three highest grossing genres by line-item revenue. Show genre and revenue rounded to cents, descending by revenue then ascending by genre name.
SELECT g.Name, ROUND(SUM(l.Quantity * l.UnitPrice), 2) AS sales FROM Genre g JOIN Track t ON t.GenreId = g.GenreId
JOIN InvoiceLine l ON l.TrackId = t.TrackId GROUP BY g.Name ORDER BY sales DESC, g.Name LIMIT 3;

-- T029 For each employee with at least one assigned customer invoice, show their last name and the date of the earliest such invoice (YYYY-MM-DD). Order by employee ID.
SELECT e.LastName, DATE(MIN(i.InvoiceDate)) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY e.EmployeeId, e.LastName ORDER BY e.EmployeeId;

-- T030 Who bought the widest variety of tracks, measured by distinct track IDs? Give the top three customer IDs, first and last names and distinct counts, most first, then lowest ID.
SELECT c.CustomerId, c.FirstName, c.LastName, COUNT(DISTINCT l.TrackId) AS diversity
FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
GROUP BY c.CustomerId, c.FirstName, c.LastName ORDER BY diversity DESC, c.CustomerId LIMIT 3;

-- T031 How many distinct genre names are available in the 'MPEG audio file' format?
SELECT COUNT(DISTINCT g.Name) FROM Genre g JOIN Track t ON t.GenreId = g.GenreId
JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId WHERE m.Name = 'MPEG audio file';

-- T032 Which single track billed to the USA in 2024 had the largest file? Give its track ID, title and size in bytes. If tied, use the lowest ID.
SELECT t.TrackId, t.Name, t.Bytes FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId WHERE i.BillingCountry = 'USA'
AND i.InvoiceDate >= '2024-01-01' AND i.InvoiceDate < '2025-01-01'
ORDER BY t.Bytes DESC, t.TrackId LIMIT 1;

-- T033 How many distinct tracks on the 'Brazilian Music' playlist have never sold?
SELECT COUNT(DISTINCT t.TrackId) FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId LEFT JOIN InvoiceLine l ON l.TrackId = t.TrackId WHERE p.Name = 'Brazilian Music' AND l.InvoiceLineId IS NULL;

-- T034 Which media formats have been used within a single album alongside other formats? Show up to five album IDs, titles and distinct format names, ordered by album ID then format name.
SELECT DISTINCT a.AlbumId, a.Title, m.Name FROM Album a JOIN Track t ON t.AlbumId = a.AlbumId
JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId WHERE EXISTS
(SELECT 1 FROM Track u WHERE u.AlbumId = a.AlbumId AND u.MediaTypeId <> t.MediaTypeId)
ORDER BY a.AlbumId, m.Name LIMIT 5;

-- T035 Among albums with at least one track, which have no purchases at all? Give the first five album IDs and titles in ascending ID order.
SELECT a.AlbumId, a.Title FROM Album a JOIN Track t ON t.AlbumId = a.AlbumId
LEFT JOIN InvoiceLine l ON l.TrackId = t.TrackId GROUP BY a.AlbumId, a.Title
HAVING COUNT(l.InvoiceLineId) = 0 ORDER BY a.AlbumId LIMIT 5;

-- T036 For each audio or video format with sales, what was the highest unit price actually paid? Give the media format name followed by the price, sorted by name.
SELECT m.Name, MAX(l.UnitPrice) FROM MediaType m JOIN Track t ON t.MediaTypeId = m.MediaTypeId
JOIN InvoiceLine l ON l.TrackId = t.TrackId GROUP BY m.Name ORDER BY m.Name;

-- T037 Which artists have tracks on five or more different playlists? Show the first five artist IDs, names and playlist counts in ascending artist ID order.
SELECT r.ArtistId, r.Name, COUNT(DISTINCT x.PlaylistId) FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId
JOIN Track t ON t.AlbumId = a.AlbumId JOIN PlaylistTrack x ON x.TrackId = t.TrackId
GROUP BY r.ArtistId, r.Name HAVING COUNT(DISTINCT x.PlaylistId) >= 5 ORDER BY r.ArtistId LIMIT 5;

-- T038 Which four billing countries sold the most Jazz units? Give country and units, highest first then alphabetically.
SELECT i.BillingCountry, SUM(l.Quantity) AS units FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Jazz'
GROUP BY i.BillingCountry ORDER BY units DESC, i.BillingCountry LIMIT 4;

-- T039 For each genre on the 'Heavy Metal Classic' playlist, show its name and the length in milliseconds of its longest track there. Sort by genre name.
SELECT g.Name, MAX(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId JOIN Genre g ON g.GenreId = t.GenreId
WHERE p.Name = 'Heavy Metal Classic' GROUP BY g.Name ORDER BY g.Name;

-- T040 Which employee supported the customer on the invoice with the most units? Return employee first name, last name, invoice ID and total units. Break ties with the lowest invoice ID.
SELECT e.FirstName, e.LastName, i.InvoiceId, SUM(l.Quantity) AS units FROM Employee e
JOIN Customer c ON c.SupportRepId = e.EmployeeId JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId GROUP BY e.EmployeeId, e.FirstName, e.LastName, i.InvoiceId
ORDER BY units DESC, i.InvoiceId LIMIT 1;

-- T041 Which genres appear in the catalogues of both Metallica and Black Sabbath? Return distinct genre names in alphabetical order.
SELECT g.Name FROM Genre g JOIN Track t ON t.GenreId = g.GenreId JOIN Album a ON a.AlbumId = t.AlbumId
JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name IN ('Metallica', 'Black Sabbath')
GROUP BY g.Name HAVING COUNT(DISTINCT r.Name) = 2 ORDER BY g.Name;

-- T042 How many different customers living in the UK bought at least one track longer than six minutes?
SELECT COUNT(DISTINCT c.CustomerId) FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
WHERE c.Country = 'United Kingdom' AND t.Milliseconds > 360000;

-- T043 For tracks on the 'Classical' playlist, show each media format and its average file size in bytes, rounded to the nearest integer and sorted by format name.
SELECT m.Name, ROUND(AVG(t.Bytes)) FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
WHERE p.Name = 'Classical' GROUP BY m.Name ORDER BY m.Name;

-- T044 Which album titles were billed on invoice number 3? Give each title once in alphabetical order, followed by the full invoice timestamp.
SELECT DISTINCT a.Title, i.InvoiceDate FROM Invoice i JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN Album a ON a.AlbumId = t.AlbumId
WHERE i.InvoiceId = 3 ORDER BY a.Title;

-- T045 Which playlists included tracks that were billed in Australia? List distinct playlist IDs and names by ascending ID.
SELECT DISTINCT p.PlaylistId, p.Name FROM Playlist p JOIN PlaylistTrack x ON x.PlaylistId = p.PlaylistId
JOIN Track t ON t.TrackId = x.TrackId JOIN InvoiceLine l ON l.TrackId = t.TrackId JOIN Invoice i ON i.InvoiceId = l.InvoiceId
WHERE i.BillingCountry = 'Australia' ORDER BY p.PlaylistId;

-- T046 Which artists appear on the Grunge playlist? Return the first five distinct artist names in alphabetical order.
SELECT DISTINCT r.Name FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId
JOIN Track t ON t.AlbumId = a.AlbumId JOIN PlaylistTrack x ON x.TrackId = t.TrackId
JOIN Playlist p ON p.PlaylistId = x.PlaylistId WHERE p.Name = 'Grunge' ORDER BY r.Name LIMIT 5;

-- T047 How many distinct registered customers bought something by Deep Purple?
SELECT COUNT(DISTINCT c.CustomerId) FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Album a ON a.AlbumId = t.AlbumId JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name = 'Deep Purple';

-- T048 Which three artists generated the most sales in 2022 based on invoice line amounts? Give artist ID, name and sales rounded to cents, largest first then by lower artist ID.
SELECT r.ArtistId, r.Name, ROUND(SUM(l.Quantity * l.UnitPrice), 2) AS sales
FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId JOIN Track t ON t.AlbumId = a.AlbumId
JOIN InvoiceLine l ON l.TrackId = t.TrackId JOIN Invoice i ON i.InvoiceId = l.InvoiceId
WHERE i.InvoiceDate >= '2022-01-01' AND i.InvoiceDate < '2023-01-01'
GROUP BY r.ArtistId, r.Name ORDER BY sales DESC, r.ArtistId LIMIT 3;

-- T049 For each support rep whose customers bought Latin music, show the rep's employee ID, surname and number of distinct Latin buyers. Sort by employee ID.
SELECT e.EmployeeId, e.LastName, COUNT(DISTINCT c.CustomerId) FROM Employee e
JOIN Customer c ON c.SupportRepId = e.EmployeeId JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Latin'
GROUP BY e.EmployeeId, e.LastName ORDER BY e.EmployeeId;

-- T050 Which two employee surnames are associated with the most distinct artists purchased by their assigned customers? Group by surname and return surname and count, highest first then surname.
SELECT e.LastName, COUNT(DISTINCT r.ArtistId) AS n FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN Album a ON a.AlbumId = t.AlbumId JOIN Artist r ON r.ArtistId = a.ArtistId
GROUP BY e.LastName ORDER BY n DESC, e.LastName LIMIT 2;

-- T051 For buyers living in Brazil, what are the three most frequently purchased genres by units? Return name and units, descending by units then alphabetical.
SELECT g.Name, SUM(l.Quantity) AS units FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Genre g ON g.GenreId = t.GenreId WHERE c.Country = 'Brazil'
GROUP BY g.Name ORDER BY units DESC, g.Name LIMIT 3;

-- T052 Which customers have purchased songs from the 'Heavy Metal Classic' playlist? Show the first five distinct customer IDs with first and last names by ID.
SELECT DISTINCT c.CustomerId, c.FirstName, c.LastName FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN PlaylistTrack x ON x.TrackId = t.TrackId JOIN Playlist p ON p.PlaylistId = x.PlaylistId
WHERE p.Name = 'Heavy Metal Classic' ORDER BY c.CustomerId LIMIT 5;

-- T053 For each media format sold to customers living in Germany, give the name of the format and the total listening time purchased in milliseconds, counting copies. Sort by format name.
SELECT m.Name, SUM(l.Quantity * t.Milliseconds) FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId WHERE c.Country = 'Germany' GROUP BY m.Name ORDER BY m.Name;

-- T054 For albums credited to U2, what was the last date each was billed? Give up to five album IDs, titles and dates (YYYY-MM-DD) with sales, most recent date first then ascending album ID.
SELECT a.AlbumId, a.Title, DATE(MAX(i.InvoiceDate)) AS latest FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId
JOIN Track t ON t.AlbumId = a.AlbumId JOIN InvoiceLine l ON l.TrackId = t.TrackId JOIN Invoice i ON i.InvoiceId = l.InvoiceId
WHERE r.Name = 'U2' GROUP BY a.AlbumId, a.Title ORDER BY latest DESC, a.AlbumId LIMIT 5;

-- T055 Which genre names occur in at least three different albums by Iron Maiden that had sales in that genre? Give genre name and count of qualifying albums, sorted by name.
SELECT g.Name, COUNT(DISTINCT a.AlbumId) FROM Genre g JOIN Track t ON t.GenreId = g.GenreId
JOIN InvoiceLine l ON l.TrackId = t.TrackId JOIN Album a ON a.AlbumId = t.AlbumId
JOIN Artist r ON r.ArtistId = a.ArtistId WHERE r.Name = 'Iron Maiden'
GROUP BY g.Name HAVING COUNT(DISTINCT a.AlbumId) >= 3 ORDER BY g.Name;

-- T056 Among customers living in the USA, who has bought both Rock and Jazz tracks? Give the first five qualifying customer IDs and last names in customer ID order.
SELECT c.CustomerId, c.LastName FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Genre g ON g.GenreId = t.GenreId WHERE c.Country = 'USA' AND g.Name IN ('Rock', 'Jazz')
GROUP BY c.CustomerId, c.LastName HAVING COUNT(DISTINCT g.Name) = 2 ORDER BY c.CustomerId LIMIT 5;

-- T057 For each support rep with purchases in the 'Protected MPEG-4 video file' format by their customers, give the rep's first name, surname and number of distinct invoices containing this format. Order by employee ID.
SELECT e.FirstName, e.LastName, COUNT(DISTINCT i.InvoiceId) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
WHERE m.Name = 'Protected MPEG-4 video file' GROUP BY e.EmployeeId, e.FirstName, e.LastName ORDER BY e.EmployeeId;

-- T058 Which artists had the most distinct tracks on the 'Brazilian Music' playlist that never sold? Return the top three artist names and counts, grouped by artist name, highest count first then alphabetically. Only include artists with unsold tracks there.
SELECT r.Name, COUNT(DISTINCT t.TrackId) AS n FROM Artist r JOIN Album a ON a.ArtistId = r.ArtistId
JOIN Track t ON t.AlbumId = a.AlbumId JOIN PlaylistTrack x ON x.TrackId = t.TrackId
JOIN Playlist p ON p.PlaylistId = x.PlaylistId LEFT JOIN InvoiceLine l ON l.TrackId = t.TrackId
WHERE p.Name = 'Brazilian Music' AND l.InvoiceLineId IS NULL GROUP BY r.Name ORDER BY n DESC, r.Name LIMIT 3;

-- T059 For purchases billed to Canada, which three album titles generated the most Rock sales? Combine identical titles. Give title and line-item revenue rounded to cents, highest first then by title.
SELECT a.Title, ROUND(SUM(l.Quantity * l.UnitPrice), 2) AS sales FROM Invoice i
JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
JOIN Genre g ON g.GenreId = t.GenreId JOIN Album a ON a.AlbumId = t.AlbumId
WHERE i.BillingCountry = 'Canada' AND g.Name = 'Rock' GROUP BY a.Title ORDER BY sales DESC, a.Title LIMIT 3;

-- T060 For each support rep with customers who purchased tracks on the 'Classical' playlist, what are the rep's ID, last name and total units of those tracks bought by their customers? Order by staff ID.
SELECT e.EmployeeId, e.LastName, SUM(l.Quantity) FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId
JOIN Invoice i ON i.CustomerId = c.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId
JOIN Track t ON t.TrackId = l.TrackId JOIN PlaylistTrack x ON x.TrackId = t.TrackId
JOIN Playlist p ON p.PlaylistId = x.PlaylistId WHERE p.Name = 'Classical'
GROUP BY e.EmployeeId, e.LastName ORDER BY e.EmployeeId;

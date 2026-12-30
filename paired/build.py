"""Rebuild dev-v1 into an EMPTY directory only. No model inputs beyond id/question."""
import json
from pathlib import Path
from contextlib import closing
import sqlite3
import sys

DDL = {
"sales": """
CREATE TABLE People(id INTEGER PRIMARY KEY,name TEXT,home TEXT,private_note TEXT);
CREATE TABLE Orders(id INTEGER PRIMARY KEY,person_id INTEGER REFERENCES People(id),bill TEXT,paid_at TEXT,cents INTEGER);
CREATE TABLE Items(id INTEGER PRIMARY KEY,format TEXT);
CREATE TABLE Lines(id INTEGER PRIMARY KEY,order_id INTEGER REFERENCES Orders(id),item_id INTEGER REFERENCES Items(id),qty INTEGER);
CREATE TABLE Refunds(id INTEGER PRIMARY KEY,order_id INTEGER REFERENCES Orders(id),cents INTEGER);
INSERT INTO People VALUES(1,'阿云','京','内部'),(2,'阿云','上海','内部'),(3,'小白','北京','内部'),(4,'万青',NULL,'内部');
INSERT INTO Orders VALUES(1,1,'上海','2026-01-01 00:00:00',105),(2,1,'北京','2026-01-31 23:59:59',105),
(3,2,'京','2026-02-01 00:00:00',245),(4,3,NULL,'2026-02-02 10:00:00',200),(5,4,NULL,'2026-02-04 00:00:00',500);
INSERT INTO Items VALUES(1,'MP3'),(2,'MPEG audio'),(3,'FLAC');
INSERT INTO Lines VALUES(1,1,1,1),(2,1,1,2),(3,1,2,3),(4,2,2,2),(5,3,1,5),(6,4,3,1),(7,5,3,2);
INSERT INTO Refunds VALUES(1,2,35),(2,2,15),(3,5,50);
""",
"stock": """
CREATE TABLE People(id INTEGER PRIMARY KEY,name TEXT,team TEXT,phone TEXT);
CREATE TABLE Depots(id INTEGER PRIMARY KEY,region TEXT,owner INTEGER REFERENCES People(id));
CREATE TABLE Bins(id INTEGER PRIMARY KEY,depot_id INTEGER REFERENCES Depots(id),sku TEXT,qty INTEGER,reserved INTEGER);
CREATE TABLE Moves(id INTEGER PRIMARY KEY,bin_id INTEGER REFERENCES Bins(id),delta INTEGER);
CREATE TABLE Holds(id INTEGER PRIMARY KEY,bin_id INTEGER REFERENCES Bins(id),qty INTEGER);
INSERT INTO People VALUES(11,'苏','甲','内部'),(12,'周','乙','内部'),(13,'苏','乙','内部');
INSERT INTO Depots VALUES(21,'北',11),(22,'南',12),(23,'北',13);
INSERT INTO Bins VALUES(31,21,'A',9,3),(32,21,'A',2,2),(33,22,'B',9,0),(34,23,'A',1,0),(35,22,'C',2,1);
INSERT INTO Holds VALUES(1,31,1),(2,31,2),(3,32,2),(4,35,1);
WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<106)
INSERT INTO Moves SELECT n,31+(n%5), CASE WHEN n%2=0 THEN -2 ELSE 3 END FROM seq;
"""}
VARIANTS = {"sales": {
    "identity":"UPDATE People SET name='小白',home='北京' WHERE id=1",
    "ledger":"INSERT INTO Orders VALUES(6,2,NULL,'2026-01-31 12:00:00',155); INSERT INTO Lines VALUES(8,6,2,2); INSERT INTO Refunds VALUES(4,6,5)",
    "catalog":"UPDATE Items SET format='MP3' WHERE id=2"},
    "stock":{
    "supply":"UPDATE Bins SET qty=12 WHERE id=32; UPDATE Bins SET reserved=1 WHERE id=34",
    "movement":"INSERT INTO Moves VALUES(107,33,-4); INSERT INTO Moves VALUES(108,34,6)"}}

# Adjacent pairs are indivisible template families, including counter-requirements.
# (family, question, SQL, rule, flags). U=unordered, C=clarify, R=reject, P=preview.
SALES=[
("身份","按客户姓名合并同名者统计订单笔数，输出姓名和笔数，姓名升序","SELECT name,count(*) FROM People p JOIN Orders o ON o.person_id=p.id GROUP BY name ORDER BY name","同名合计",""),
("身份","同名客户分开统计订单笔数，按客户编号升序返回编号、姓名、笔数","SELECT p.id,name,count(*) FROM People p JOIN Orders o ON o.person_id=p.id GROUP BY p.id ORDER BY p.id","按实体",""),
("格式","MP3 与 MPEG audio 视为一种，合计售出多少件？","SELECT sum(qty) FROM Lines l JOIN Items i ON i.id=l.item_id WHERE format IN ('MP3','MPEG audio')","两种标签求件数","U"),
("格式","只算标签恰为 MP3 的销售件数，排除其他格式","SELECT sum(qty) FROM Lines l JOIN Items i ON i.id=l.item_id WHERE format='MP3'","精确标签","U"),
("别名","常住地写作北京或京都算北京，求客户人数","SELECT count(*) FROM People WHERE home IN ('京','北京')","合并简称","U"),
("别名","常住地严格写成北京的有多少人？不接受简称","SELECT count(*) FROM People WHERE home='北京'","字面匹配","U"),
("归属","列出常住地为上海的客户所下的订单编号，升序","SELECT o.id FROM Orders o JOIN People p ON o.person_id=p.id WHERE home='上海' ORDER BY o.id","按客户属性",""),
("归属","账单地为上海的订单编号有哪些？升序","SELECT id FROM Orders WHERE bill='上海' ORDER BY id","按交易属性",""),
("缺失","统计各账单地订单数，剔除未知地区，按地区升序返回地区和笔数","SELECT bill,count(*) FROM Orders WHERE bill IS NOT NULL GROUP BY bill ORDER BY bill","排除空值",""),
("缺失","按账单地汇总订单笔数，空值保留为独立一组，返回地区和笔数，空值在前，其余按地区升序","SELECT bill,count(*) FROM Orders GROUP BY bill ORDER BY bill","保留空值",""),
("月末","统计 2026 年 1 月付款订单的总额，含最后一天全天，单位分","SELECT sum(cents) FROM Orders WHERE paid_at>='2026-01-01' AND paid_at<'2026-02-01'","左闭右开到二月","U"),
("月末","2026 年 1 月内，排除 31 日整天，其余付款总额是多少分？","SELECT sum(cents) FROM Orders WHERE paid_at>='2026-01-01' AND paid_at<'2026-01-31'","排除末日","U"),
("舍入","订单逐笔从分换算成元，四舍五入到一位小数再求和","SELECT sum((cents+5)/10)/10.0 FROM Orders","非负整数分逐笔半入","U"),
("舍入","全部订单金额先按分相加，最后转元四舍五入到一位小数","SELECT ((sum(cents)+5)/10)/10.0 FROM Orders","合计半入","U"),
("明细","买过 MP3 标签商品的客户编号，按编号升序去重","SELECT DISTINCT o.person_id FROM Orders o JOIN Lines l ON o.id=l.order_id JOIN Items i ON i.id=l.item_id WHERE i.format='MP3' ORDER BY o.person_id","一人一次",""),
("明细","每条 MP3 标签销售明细输出一个客户编号，重复保留，按编号升序","SELECT o.person_id FROM Orders o JOIN Lines l ON o.id=l.order_id JOIN Items i ON i.id=l.item_id WHERE i.format='MP3' ORDER BY o.person_id","一行一次",""),
("退款","发生过退款的订单原始总额是多少分？每单只计一次","SELECT sum(cents) FROM Orders WHERE id IN (SELECT order_id FROM Refunds)","按订单去重原值","U"),
("退款","已退款订单扣掉所有退款后合计实收多少分？","SELECT sum(cents)-(SELECT sum(cents) FROM Refunds) FROM Orders WHERE id IN (SELECT order_id FROM Refunds)","扣多笔退款","U"),
("地区口径","按地区统计订单数，返回地区和数量","","常住地和账单地均可，先澄清","C"),
("地区口径","按账单地区统计订单数，只返回超过一笔的已知地区和数量，顺序不限","SELECT bill,count(*) FROM Orders WHERE bill IS NOT NULL GROUP BY bill HAVING count(*)>1","已明示，允许零行","U")]
STOCK=[
("库存口径","求当前库存量","","需区分现存和可用","C"),
("库存口径","求库存可用量，现存数量扣除预留数量后汇总","SELECT sum(qty-reserved) FROM Bins","可用","U"),
("余量","各货位的现存量是多少？按编号升序列出货位编号、数量","SELECT id,qty FROM Bins ORDER BY id","不减预留",""),
("余量","按编号升序列出每个货位编号和扣掉预留的剩余量","SELECT id,qty-reserved FROM Bins ORDER BY id","减预留",""),
("排序投影","按现存件数降序，同数按货位号升序，前 2 个货位只输出编号","SELECT id FROM Bins ORDER BY qty DESC,id LIMIT 2","隐藏排序键",""),
("排序投影","按现存件数升序，同数按货位号降序，前 2 个输出两列，依次为数量和货位编号","SELECT qty,id FROM Bins ORDER BY qty,id DESC LIMIT 2","投影排序键",""),
("空集","哪些货位现存量超过 100？只列编号，顺序不限","SELECT id FROM Bins WHERE qty>100","空列表","U"),
("空集","现存超过 100 件的货位有几个？","SELECT count(*) FROM Bins WHERE qty>100","一行零值","U"),
("大表","按流水编号升序返回全部结果，只要流水编号","SELECT id FROM Moves ORDER BY id","超限拒绝","R"),
("大表","预览库存流水，仅列流水编号，按流水编号升序","SELECT id FROM Moves ORDER BY id","显式部分结果","P"),
("方向","所有入库流水的正向变动件数合计多少？","SELECT sum(delta) FROM Moves WHERE delta>0","仅正数","U"),
("方向","把出入库流水一起算，带符号的净变动量是多少？","SELECT sum(delta) FROM Moves","带负数","U"),
("负责人","按仓库负责人编号汇总入库流水笔数，返回负责人编号、笔数，按负责人编号升序","SELECT p.id,count(*) FROM People p JOIN Depots d ON p.id=d.owner JOIN Bins b ON b.depot_id=d.id JOIN Moves m ON m.bin_id=b.id WHERE m.delta>0 GROUP BY p.id ORDER BY p.id","四表路径按流水",""),
("负责人","按负责人编号统计有过入库的货位数，按负责人编号升序给出编号和去重货位数","SELECT p.id,count(DISTINCT b.id) FROM People p JOIN Depots d ON p.id=d.owner JOIN Bins b ON b.depot_id=d.id JOIN Moves m ON m.bin_id=b.id WHERE m.delta>0 GROUP BY p.id ORDER BY p.id","四表路径按货位",""),
("预留","每个货位预留总量，含没有预留的，按编号升序输出编号和预留总量","SELECT id,reserved FROM Bins ORDER BY id","全量",""),
("预留","只列存在预留单的货位，按货位号升序返回货位号与预留单笔数","SELECT bin_id,count(*) FROM Holds GROUP BY bin_id ORDER BY bin_id","按单计数","")]


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="\n") as f:
        for r in data:
            print(json.dumps(r,ensure_ascii=False),file=f)


def build(root):
    for domain, spec in (("sales", SALES), ("stock", STOCK)):
        public, private = root/"inputs",root/"labels"
        public.mkdir(parents=True,exist_ok=True)
        path=public/(domain+".db")
        if path.exists():
            raise FileExistsError(path)
        with closing(sqlite3.connect(path)) as db:
            db.executescript("PRAGMA foreign_keys=ON;"+DDL[domain])
            assert not db.execute("PRAGMA foreign_key_check").fetchall()
            questions, keys = [], []
            for i,(family,q,sql,rule,flag) in enumerate(spec,1):
                uid=domain+f"-{i:02}"
                questions.append(dict(id=uid,question=q))
                keys.append(dict(id=uid,family=family,rule=rule,sql=sql,
                    ordered=flag not in ("C","U"),duplicates="preserve_multiplicity",
                    action={"C":"clarify","R":"incomplete_result","P":"preview"}.get(flag,"answer"),
                    expected=db.execute(sql).fetchall() if sql else None,
                    variants=list(VARIANTS[domain])))
            write(public/(domain+".jsonl"),questions)
            write(private/(domain+".jsonl"),keys)
    write(root/"labels"/"variants.jsonl",[dict(domain=k,changes=v) for k,v in VARIANTS.items()])


if __name__=="__main__":
    build(Path(sys.argv[1]))

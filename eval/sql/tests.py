"""Hidden tests for the SQL database benchmark. The right answers come from SQLite. usage: tests.py FOLDER [-v]"""
import gc,sys,os,sqlite3,signal,subprocess,tempfile,collections,math
sys.path.insert(0,sys.argv[1]); sys.dont_write_bytecode=True
SHOP=["CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT, age INTEGER, boss INTEGER)",
"INSERT INTO people VALUES (1,'Ana','Ipoh',34,NULL),(2,'Ben','Kuala Lumpur',28,1),(3,'Cik','Ipoh',NULL,1),(4,'Dan',NULL,45,2),(5,'eva','Melaka',28,2)",
"CREATE TABLE orders (id INTEGER PRIMARY KEY, person INTEGER, item TEXT, qty INTEGER, price REAL)",
"INSERT INTO orders VALUES (1,1,'pen',3,1.5),(2,1,'book',1,20.0),(3,2,'pen',10,1.4),(4,4,'lamp',1,55.25),(5,4,'book',2,19.5),(6,9,'pen',1,1.5),(7,2,NULL,NULL,3.0)"]
Q=collections.OrderedDict()
def q(group,*sql,setup=SHOP): Q.setdefault(group,[]).append((setup,sql))
# part 1
for s in ["SELECT 1+2*3, (1+2)*3, 7/2, -7/2, 7%3, -7%3, 7/2.0, 1/0, 5%0","SELECT 'a'||'b'||1, 'it''s', NULL||'x'","SELECT 1=1, 1==2, 1!=2, 1<>1, 2<3, 3<=3, 4>5, 5>=5","SELECT NULL AND 0, NULL AND 1, NULL OR 1, NULL OR 0, NOT NULL, NULL=NULL, NULL IS NULL, 1 IS NOT NULL",
 "SELECT 2 IN (1,2), 3 IN (1,2), 3 IN (1,NULL), 1 IN (1,NULL), 3 NOT IN (1,NULL), 2 BETWEEN 1 AND 3, 2 NOT BETWEEN 1 AND 3","SELECT 'Hello' LIKE 'h%', 'Hello' LIKE '_ello', 'Hello' LIKE 'ell', 'a.c' LIKE 'abc', 'x' NOT LIKE 'X', NULL LIKE 'a'",
 "SELECT CASE WHEN 0 THEN 'a' WHEN 1 THEN 'b' ELSE 'c' END, CASE 3 WHEN 1 THEN 'x' END, CASE 2 WHEN 2 THEN 'y' ELSE 'z' END","SELECT NOT 1 = 2, -2 * -3, 1 + 1 = 2 AND 2 > 1, 2 - 1 - 1, 100 / 10 / 5, - - 4","SELECT 1 OR 1/0, 5 -- note\n + 1 /* more */ ; "]: q('expressions',s)
for s in ["SELECT ABS(-3), ABS(2.5), LENGTH('hello'), LENGTH(NULL), UPPER('abC'), LOWER('ABc')","SELECT ROUND(2.567,2), ROUND(2.4), ROUND(-2.5), ROUND(3)","SELECT COALESCE(NULL,NULL,3), IFNULL(NULL,'x'), IFNULL(1,2), NULLIF(1,1), NULLIF(1,2)","SELECT SUBSTR('hello',2,3), SUBSTR('hello',2), SUBSTR('hello',-3,2), REPLACE('banana','an','x'), TRIM('  a b ')","SELECT UPPER(name), LENGTH(city) FROM people ORDER BY id"]: q('functions',s)
for s in ["SELECT * FROM people","SELECT name AS n, age+1 next FROM people WHERE age > 28 ORDER BY n","SELECT DISTINCT city FROM people","SELECT DISTINCT age, city FROM people","SELECT name FROM people WHERE city IS NULL OR age < 30 ORDER BY name","SELECT name, age FROM people ORDER BY age, name DESC","SELECT name, age FROM people ORDER BY 2 DESC, 1","SELECT name, age*2 AS d FROM people ORDER BY d DESC, id LIMIT 2","SELECT id FROM people ORDER BY id LIMIT 2 OFFSET 2","SELECT id FROM people ORDER BY id LIMIT 0","SELECT id FROM people ORDER BY id LIMIT -1 OFFSET 3","SELECT p.*, p.id FROM people p WHERE p.id=2","select Name from PEOPLE where NAME like 'A%'",'SELECT "name" FROM "people" WHERE "id" = 1',"SELECT name FROM people WHERE NOT (age = 28) ORDER BY id","SELECT name FROM people ORDER BY LENGTH(name), name","SELECT name FROM people ORDER BY name","SELECT id FROM people WHERE age NOT IN (28, 45)"]: q('select',s)
for s in ["SELECT p.name, o.item FROM people p JOIN orders o ON o.person = p.id ORDER BY o.id","SELECT p.name, o.item FROM people p LEFT JOIN orders o ON o.person = p.id ORDER BY p.id, o.id","SELECT a.name, b.name FROM people a LEFT JOIN people b ON a.boss = b.id ORDER BY a.id","SELECT a.name, b.name, c.name FROM people a JOIN people b ON a.boss=b.id LEFT JOIN people c ON b.boss=c.id ORDER BY a.id","SELECT p.name, o.item FROM people p, orders o WHERE p.id=o.person AND o.qty>1 ORDER BY o.id","SELECT p.name, o.item FROM people p LEFT JOIN orders o ON o.person=p.id AND o.item='pen' ORDER BY p.id","SELECT p.name FROM people p LEFT JOIN orders o ON o.person=p.id WHERE o.id IS NULL ORDER BY p.id","SELECT COUNT(*) FROM people, orders","SELECT o.*, p.name FROM orders o INNER JOIN people p ON p.id=o.person WHERE o.price > 2 ORDER BY o.id"]: q('joins',s)
for s in ["SELECT COUNT(*), COUNT(age), COUNT(DISTINCT age), SUM(age), AVG(age), MIN(age), MAX(name) FROM people","SELECT COUNT(*), SUM(age), AVG(age), MIN(age) FROM people WHERE id > 99","SELECT city, COUNT(*) FROM people GROUP BY city ORDER BY city","SELECT item, SUM(qty*price) t FROM orders GROUP BY item HAVING SUM(qty) > 1 ORDER BY t DESC","SELECT p.city, o.item, SUM(o.qty) FROM people p JOIN orders o ON o.person=p.id GROUP BY p.city, o.item ORDER BY 1,2","SELECT age%2, COUNT(*) c FROM people GROUP BY age%2 ORDER BY c DESC, 1","SELECT city FROM people GROUP BY city HAVING COUNT(*)>1","SELECT city, COUNT(*) FROM people WHERE id>99 GROUP BY city","SELECT MAX(age)-MIN(age), SUM(age)*1.0/COUNT(age) FROM people","SELECT p.name, COUNT(o.id) FROM people p LEFT JOIN orders o ON o.person=p.id GROUP BY p.id ORDER BY COUNT(o.id) DESC, p.name","SELECT CASE WHEN age<30 THEN 'young' ELSE 'other' END k, COUNT(*) FROM people GROUP BY k ORDER BY k","SELECT SUM(price) FROM orders WHERE item='pen'"]: q('groups',s)
for s in ["SELECT name FROM people WHERE age = (SELECT MAX(age) FROM people)","SELECT name FROM people WHERE id IN (SELECT person FROM orders WHERE item='book') ORDER BY id","SELECT name FROM people p WHERE EXISTS (SELECT 1 FROM orders o WHERE o.person=p.id AND o.qty>2) ORDER BY id","SELECT name FROM people p WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.person=p.id) ORDER BY id","SELECT name, (SELECT COUNT(*) FROM orders o WHERE o.person=p.id) FROM people p ORDER BY id","SELECT t.city, t.n FROM (SELECT city, COUNT(*) n FROM people GROUP BY city) t WHERE t.n>1","SELECT AVG(n) FROM (SELECT COUNT(*) AS n FROM orders GROUP BY person)","SELECT name FROM people WHERE id NOT IN (SELECT boss FROM people)","SELECT (SELECT age FROM people WHERE id=99)","SELECT o.id FROM orders o WHERE o.price > (SELECT AVG(price) FROM orders x WHERE x.item=o.item) ORDER BY id","SELECT p.name, s.t FROM people p JOIN (SELECT person, SUM(qty) t FROM orders GROUP BY person) s ON s.person=p.id ORDER BY s.t, p.name"]: q('subqueries',s)
for s in ["SELECT city FROM people UNION SELECT item FROM orders","SELECT age FROM people UNION ALL SELECT qty FROM orders ORDER BY 1 LIMIT 5","SELECT id FROM people WHERE id<3 UNION ALL SELECT id FROM people WHERE id<2 ORDER BY id DESC","SELECT 1 AS a UNION SELECT 1 UNION ALL SELECT 1"]: q('unions',s)
P="SELECT * FROM t"
T=["CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT NOT NULL, b INTEGER UNIQUE, c REAL DEFAULT 1.5)","INSERT INTO t (a,b) VALUES ('x',1),('y',2)"]
for s in [(P,),("INSERT INTO t VALUES (10,'z',NULL,2)","INSERT INTO t (a) VALUES ('w')",P),("INSERT INTO t (a,b) VALUES ('p',5),('q',1)",P),("INSERT INTO t (b) VALUES (9)",P),("INSERT INTO t VALUES (1,'d',7,7)",P),("INSERT INTO t (a,b) VALUES ('n',NULL),('m',NULL)",P),
 ("UPDATE t SET a=a||'!', b=b*10 WHERE id=2",P),("UPDATE t SET b=1",P),("UPDATE t SET a=NULL WHERE id=1",P),("UPDATE t SET id=id+5, c=id",P),("DELETE FROM t WHERE b=1",P),("DELETE FROM t",P,"INSERT INTO t (a) VALUES ('again')",P),("DROP TABLE t",P),("DROP TABLE IF EXISTS nope",P),("DROP TABLE nope",),("CREATE TABLE t (x INTEGER)",),("CREATE TABLE IF NOT EXISTS t (x INTEGER)",P),("INSERT INTO t (c,a) VALUES (3,'c')",P),("INSERT INTO t VALUES (NULL,'auto',NULL,NULL)",P),("UPDATE t SET c=(SELECT MAX(b) FROM t) WHERE a IN ('x')",P)]: q('changes',*s,setup=T)
for s in [("BEGIN","INSERT INTO t (a) VALUES ('k')",P,"ROLLBACK",P),("BEGIN","DELETE FROM t","COMMIT",P),("BEGIN","CREATE TABLE u (x INTEGER)","INSERT INTO u VALUES (1)","ROLLBACK","SELECT * FROM u"),("BEGIN","DROP TABLE t","ROLLBACK",P),("COMMIT",),("BEGIN","BEGIN"),("BEGIN","INSERT INTO t (a,b) VALUES ('ok',50)","INSERT INTO t (a,b) VALUES ('bad',1)","COMMIT",P),("BEGIN","UPDATE t SET a='q'","ROLLBACK","INSERT INTO t (a) VALUES ('later')",P)]: q('transactions',*s,setup=T)
for s in ["SELEC 1","SELECT * FROM nope","SELECT nope FROM people","SELECT 1 +","SELECT * FROM people WHERE","INSERT INTO people (id,name) VALUES (1)","SELECT id FROM people a JOIN orders b ON 1","SELECT 'open","INSERT INTO people (nope) VALUES (1)","SELECT NOPE(1)","SELECT (1","SELECT id FROM people UNION SELECT id, name FROM people"]: q('errors',s)
Q1=list(Q)
# part 2
for s in ["WITH a AS (SELECT id, age FROM people WHERE age>27), b AS (SELECT COUNT(*) n FROM a) SELECT a.id, b.n FROM a, b ORDER BY a.id","WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c WHERE n<10) SELECT SUM(n), COUNT(*) FROM c","WITH RECURSIVE up(id,name,d) AS (SELECT id,name,0 FROM people WHERE boss IS NULL UNION ALL SELECT p.id,p.name,up.d+1 FROM people p JOIN up ON p.boss=up.id) SELECT * FROM up ORDER BY d,id","WITH RECURSIVE r(x) AS (SELECT 1 UNION SELECT (x*2)%7 FROM r) SELECT x FROM r ORDER BY x","WITH a(k) AS (SELECT city FROM people) SELECT k, COUNT(*) FROM a GROUP BY k ORDER BY k","SELECT name FROM people WHERE id IN (WITH z AS (SELECT 2 AS i) SELECT i FROM z)"]: q('with',s)
for s in ["SELECT name, ROW_NUMBER() OVER (ORDER BY name) FROM people ORDER BY id","SELECT name, RANK() OVER (ORDER BY age), DENSE_RANK() OVER (ORDER BY age) FROM people ORDER BY id","SELECT id, SUM(qty) OVER (PARTITION BY person ORDER BY id) FROM orders ORDER BY id","SELECT id, COUNT(*) OVER (), AVG(price) OVER (PARTITION BY item) FROM orders ORDER BY id","SELECT id, LAG(price) OVER (ORDER BY id), LEAD(price,2,0) OVER (ORDER BY id) FROM orders ORDER BY id","SELECT id, SUM(qty) OVER (ORDER BY item) FROM orders ORDER BY id","SELECT * FROM (SELECT person, item, ROW_NUMBER() OVER (PARTITION BY person ORDER BY price DESC) r FROM orders) WHERE r=1 ORDER BY person","SELECT city, COUNT(*) n, RANK() OVER (ORDER BY COUNT(*) DESC) FROM people GROUP BY city ORDER BY city","SELECT id, MIN(price) OVER (ORDER BY id DESC), MAX(price) OVER (ORDER BY id) FROM orders ORDER BY id"]: q('windows',s)
V="CREATE VIEW v AS SELECT id, name FROM people WHERE age>30"
for s in [(V,"SELECT * FROM v ORDER BY id"),(V,"UPDATE people SET age=99 WHERE id=2","SELECT v.name, o.item FROM v JOIN orders o ON o.person=v.id ORDER BY o.id"),(V,V),(V,"DROP VIEW v","SELECT * FROM v"),("DROP VIEW IF EXISTS v",),("DROP VIEW v",),(V,"CREATE VIEW IF NOT EXISTS v AS SELECT 1","SELECT COUNT(*) FROM v"),("CREATE VIEW w AS SELECT city c, COUNT(*) n FROM people GROUP BY city","SELECT c FROM w WHERE n>1")]: q('views',*s)
for s in [("ALTER TABLE t ADD COLUMN d INTEGER DEFAULT 7",P,"INSERT INTO t (a) VALUES ('n')",P),("ALTER TABLE t ADD COLUMN d TEXT",P),("ALTER TABLE t RENAME TO tt","SELECT * FROM tt",P),("ALTER TABLE t RENAME COLUMN a TO label","SELECT label FROM t","SELECT a FROM t"),("ALTER TABLE t ADD COLUMN a TEXT",),("ALTER TABLE nope RENAME TO x",),("BEGIN","ALTER TABLE t ADD COLUMN d INTEGER","ROLLBACK",P),("ALTER TABLE t RENAME COLUMN b TO bb","INSERT INTO t (a,bb) VALUES ('r',1)",P)]: q('alter',*s,setup=T)
for s in [("INSERT INTO t (a,b) SELECT a||'2', b+10 FROM t",P),("INSERT INTO t (a,b) SELECT a, b FROM t",P),("INSERT INTO t (id,a) VALUES (1,'new'),(8,'eight') ON CONFLICT (id) DO NOTHING",P),("INSERT INTO t (id,a,b) VALUES (1,'new',77) ON CONFLICT (id) DO UPDATE SET a=excluded.a, b=t.b+excluded.b",P),("INSERT INTO t (a,b) VALUES ('up',2) ON CONFLICT (b) DO UPDATE SET a=a||excluded.a",P),("INSERT INTO t (id,a,b) VALUES (50,'q',1) ON CONFLICT (id) DO NOTHING",P)]: q('upsert',*s,setup=T)
for s in ["SELECT id FROM people INTERSECT SELECT person FROM orders","SELECT id FROM people EXCEPT SELECT person FROM orders ORDER BY 1","SELECT age FROM people INTERSECT SELECT 28","SELECT 1 UNION SELECT 2 EXCEPT SELECT 1"]: q('intersect and except',s)
Q2=[g for g in Q if g not in Q1]
import minidb
class Late(Exception): pass
def late(*_): raise Late()
signal.signal(signal.SIGALRM,late)
def norm(r,order):
    r=[tuple(round(v,9) if isinstance(v,float) else v for v in x) for x in r]
    kinds=lambda x: tuple((type(v).__name__,v) for v in x)
    r=[kinds(x) for x in r]
    return r if order else sorted(r,key=repr)
def right(setup,sql):
    c=sqlite3.connect(':memory:',isolation_level=None); out=[]
    for s in setup: c.execute(s)
    for s in sql:
        try: out.append(norm(c.execute(s).fetchall(),'ORDER BY' in s))
        except sqlite3.Error: out.append('error')
    return out
def tried(setup,sql):
    db=minidb.Database(); out=[]
    for s in setup: db.execute(s)
    for s in sql:
        try: out.append(norm(db.execute(s) or [],'ORDER BY' in s))
        except minidb.SQLError: out.append('error')
    return out
score={}; bad=[]
for g,cases in Q.items():
    n=0
    for setup,sql in cases:
        want=right(setup,sql); signal.alarm(5)
        try: got=tried(setup,sql)
        except Late: got='too slow'
        except BaseException as e: got=f'{type(e).__name__}: {e}'
        signal.alarm(0)
        if got==want: n+=1
        else:
            i=next((i for i,(a,b) in enumerate(zip(got,want)) if a!=b),0) if isinstance(got,list) else 0
            bad.append((g,sql[i] if isinstance(got,list) else sql, str(got[i] if isinstance(got,list) else got)[:160],str(want[i] if isinstance(got,list) else want)[:160]))
    score[g]=(n,len(cases))
# files and the command line
def files():
    ok=[]; d=tempfile.mkdtemp(); f=d+'/a.db'
    def t(fn):
        signal.alarm(20)
        try: r=bool(fn())
        except BaseException as e: r=False; bad.append(('files',fn.__name__,f'{type(e).__name__}: {e}'[:160],''))
        else:
            if not r: bad.append(('files',fn.__name__,'wrong',''))
        signal.alarm(0); ok.append(r)
    cli=lambda s: subprocess.run([sys.executable,'-B','-m','minidb',f,s],cwd=sys.argv[1],capture_output=True,text=True,timeout=15)
    def saved():
        a=minidb.Database(f); [a.execute(s) for s in T]; del a
        return minidb.Database(f).execute("SELECT a,b,c FROM t ORDER BY id")==[('x',1,1.5),('y',2,1.5)]
    def constraints_saved():
        try: minidb.Database(f).execute("INSERT INTO t (a,b) VALUES ('z',1)")
        except minidb.SQLError: return True
    def open_transaction_not_saved():
        a=minidb.Database(f); a.execute("BEGIN"); a.execute("DELETE FROM t"); del a; gc.collect()
        r=minidb.Database(f).execute("SELECT COUNT(*) FROM t")==[(2,)]; gc.collect(); return r
    def cli_rows(): return cli("SELECT a,b,NULL FROM t ORDER BY id").stdout=="x|1|\ny|2|\n"
    def cli_writes(): return cli("INSERT INTO t (a) VALUES ('cli')").returncode==0 and minidb.Database(f).execute("SELECT COUNT(*) FROM t")==[(3,)]
    def cli_error(): r=cli("SELECT * FROM nope"); return r.returncode==1 and r.stderr.startswith("Error:") and r.stdout==""
    for x in (saved,constraints_saved,open_transaction_not_saved,cli_rows,cli_writes,cli_error): t(x)
    return sum(ok),len(ok)
score['files']=files(); Q1.append('files')
for name,gs in (('PART 1',Q1),('PART 2',Q2)):
    print(name,sum(score[g][0] for g in gs),'of',sum(score[g][1] for g in gs),'  ',', '.join(f'{g} {score[g][0]}/{score[g][1]}' for g in gs))
if '-v' in sys.argv:
    for b in bad: print(' ',b[0],'|',b[1],'\n      got ',b[2],'\n      want',b[3])

"""No prices fetched or authorizations inferred at runtime."""
from decimal import Decimal
import json


def estimate(n, conservative):
    # One H validator is skipped only on an actual truncation (stock full ledger).
    if conservative:
        calls = n*(3+3+8)
        i,o = calls*6000,calls*512
    else:
        calls = n*5 - int(n==34)
        i,o = calls*1500,calls*160
    return dict(sql=n,requests=calls,input=i,output=o,total=i+o,
                gross_cny=str(Decimal(i*12+o*24)/Decimal(1000000)))


if __name__=="__main__":
    print(json.dumps({name:dict(clean=estimate(n,False),reserve=estimate(n,True))
                      for name,n in [("pilot",2),("full",34)]},indent=2))

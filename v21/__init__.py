"""P2.1 isolated experimental protocol. No implicit provider credentials."""
import os
os.environ["ASKDATA_OFFLINE"]="1"
for flag in ("LANGCHAIN_TRACING","LANGCHAIN_TRACING_V2","LANGSMITH_TRACING"):
    os.environ[flag]="false"

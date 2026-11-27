"""Step 10 runtime adaptation; accepted Step 9 sources remain byte-for-byte unchanged."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import sys
import unicodedata

ROOT = Path('/app')
payload = json.loads(Path('/opt/payload.json').read_bytes())
for name, expected in payload['app_sha256'].items():
    with (ROOT/name).open('rb') as handle:
        actual = hashlib.file_digest(handle,'sha256').hexdigest()
    if actual != expected:
        raise RuntimeError('Packaged file verification failed: '+name)
if sqlite3.sqlite_version != '3.50.4' or unicodedata.unidata_version != '15.1.0':
    raise RuntimeError('Frozen index runtime compatibility failed')
with sqlite3.connect(':memory:') as probe:
    probe.execute('CREATE VIRTUAL TABLE probe USING fts5(title)')
sys.path.insert(0,str(ROOT))
import search_api
import uvicorn


@search_api.app.get('/api/staging-identity')
def staging_identity():
    engine=search_api.app.state.engine
    with engine.lock:
        query_only=engine.connection.execute('PRAGMA query_only').fetchone()[0]
        catalog_rows=engine.connection.execute('SELECT count(*) FROM products').fetchone()[0]
        sqlite_source_id=engine.connection.execute('SELECT sqlite_source_id()').fetchone()[0]
    return {'payload_sha256':hashlib.sha256(Path('/opt/payload.json').read_bytes()).hexdigest(),
            'sqlite':sqlite3.sqlite_version,'unicode':unicodedata.unidata_version,
            'query_only':query_only,'catalog_rows':catalog_rows,'sqlite_source_id':sqlite_source_id,
            'sqlite_library_sha256':hashlib.sha256(Path('/opt/sqlite/libsqlite3.so.0').read_bytes()).hexdigest(),
            'python':sys.version.split()[0],
            'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
            'fts5_probe':True,'packaged_files_verified':len(payload['app_sha256'])}


if __name__ == '__main__':
    uvicorn.run(search_api.app,host='0.0.0.0',port=8080,workers=1,access_log=False)

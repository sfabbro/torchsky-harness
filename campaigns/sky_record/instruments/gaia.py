"""Write the sources of Gaia DR4 around a place to a list for check.py.

usage: gaia.py RA DEC RADIUS OUT.csv   (all in degrees)
"""

import sys
import urllib.parse
import urllib.request

ra, dec, radius = map(float, sys.argv[1:4])
query = (
    "SELECT source_id, ref_epoch, ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr4.gaia_source "
    f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {radius}))"
)
form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
address = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(form)
request = urllib.request.Request(address, headers={"User-Agent": "torchsky-harness"})
with urllib.request.urlopen(request, timeout=120) as answer, open(sys.argv[4], "wb") as out:
    out.write(answer.read())

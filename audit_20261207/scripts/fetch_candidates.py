"""Download candidate charts into audit_20261207/new_images and record their URLs.
Nothing is deleted: files that are not images are only reported and left alone."""
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image

D = Path(__file__).resolve().parents[1] / "new_images"
UA = "Mozilla/5.0 (compatible; chart-audit/1.0)"
FF = "https://fullfact.org/media/images/"
FFB = "https://fullfact.org/sites/fullfact.org/files/"
VG = "https://venngage-wordpress.s3.amazonaws.com/uploads/2017/08/misleading-graphs-"
WC = "https://commons.wikimedia.org/wiki/Special:FilePath/"
OW = "https://ourworldindata.org/grapher/"
URLS = {
    "ff_gateshead.png": FF + "gateshead_leaflet.width-800.png",
    "ff_suffolk.png": FF + "suffolk_coastal.width-800.png",
    "ff_yougov.png": FF + "gateshead_yougov_2.width-800.png",
    "eu_biden.png": "https://data.europa.eu/apps/data-visualisation-guide/A%20deep%20dive%20into%20bar%20charts%20047791ead2e848bdb3d0afcd1bf2bd4a/biden-harris-bars.png",
    "fd_bush.png": "https://flowingdata.com/wp-content/uploads/2012/08/Bush-cuts-620x458.png",
    "wc_macworld.png": WC + "Misleading_macworld_3d_pie_chart.png?width=1200",
    "wc_trumpclaims.png": WC + "2017-_Donald_Trump_-_graph_-_false_or_misleading_claims.png?width=1200",
    "wc_btw05.jpg": WC + "BTW05_ho_re_2257_ARD.jpg?width=1200",
    "wc_ep2004.png": WC + "Bar_chart_EP_election_2004_1999.png?width=1200",
    "wc_uspres.png": WC + "United_States_presidential_election_results_bar_graph.png?width=1200",
    "owid_life.png": OW + "life-expectancy.png?tab=line&country=ITA~USA~JPN",
    "owid_co2.png": OW + "co2-emissions-per-capita.png?tab=line&country=ITA~USA~JPN",
    "owid_pop.png": OW + "population.png?tab=discrete-bar&country=ITA~FRA~DEU~ESP~GBR",
    "fred_unrate.png": "https://fred.stlouisfed.org/graph/fredgraph.png?id=UNRATE",
    "fred_gdp.png": "https://fred.stlouisfed.org/graph/fredgraph.png?id=GDPC1",
    "noaa_co2.png": "https://gml.noaa.gov/webdata/ccgg/trends/co2_data_mlo.png",
    "nasa_temp.png": "https://data.giss.nasa.gov/gistemp/graphs_v4/graph_data/Global_Mean_Estimates_based_on_Land_and_Ocean_Data/graph.png",
    "bls_unemp.png": "https://www.bls.gov/charts/employment-situation/civilian-unemployment-rate.png",
    "eia_elec.png": "https://www.eia.gov/energyexplained/electricity/images/generation-major-source.png",
    "nsidc_ice.png": "https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/images/09_Sep/N_09_extent_v3.0.png",
}
for n in ["1_0.png", "11.PNG", "13.PNG", "14.PNG", "2.jpg", "6.PNG", "7_0.PNG"]:
    stem, ext = n.rsplit(".", 1)
    URLS[f"ff_bad_{stem}.{ext.lower()}"] = FFB + "graph_bad_" + n
for n in [10, 11, 12, 14, 16, 17, 19, 20, 22, 24]:
    URLS[f"vg_{n}.png"] = VG + f"{n}.png"

for name, url in URLS.items():
    target = D / name
    if target.exists():
        continue
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        target.write_bytes(urllib.request.urlopen(req, timeout=40).read())
        with Image.open(target) as im:
            print(name, im.format, im.size)
    except Exception as error:
        print("FAILED", name, str(error)[:100])
    time.sleep(1)
(D / "urls.json").write_text(json.dumps(URLS, indent=1))

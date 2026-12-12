// =============================================================================
// CME434 – Land Parcel Valuation – Google Earth Engine feature export
// Paste into https://code.earthengine.google.com and press Run.
// Then: Tasks tab -> RUN both exports -> download from Google Drive folder
// "CME434_GEE" into data/layers/ :
//     gee_features.tif   (9 bands, 30 m, EPSG:32636)
//     S2_RGB_<date>.tif  (true colour, 10 m)  – the date is in the file name
// GEE is used ONLY at data-preparation time; the web app never calls it.
// =============================================================================

// ---- CONFIG (keep identical to config.py) -----------------------------------
var BBOX  = [32.55, 39.38, 33.08, 39.88];   // lon_min, lat_min, lon_max, lat_max
var CRS   = 'EPSG:32636';
var START = '2026-06-01';                    // recent summer, low cloud
var END   = '2026-11-30';
var FOLDER = 'CME434_GEE';
// -----------------------------------------------------------------------------

var aoi = ee.Geometry.Rectangle(BBOX);
Map.centerObject(aoi, 12);
Map.addLayer(ee.Image().paint(ee.FeatureCollection([ee.Feature(aoi)]), 0, 2), {palette: ['yellow']}, 'Study area');

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(START, END);

// ---------- 1. Recent single Sentinel-2 RGB scene with its date --------------
// For every acquisition day: how much of the study area do that day's tiles cover, and how cloudy are they?
// Pick the most recent day that covers the WHOLE district with few clouds, and mosaic its tiles.
var days = s2.aggregate_array('system:time_start')
             .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct();
var dayStats = ee.FeatureCollection(days.map(function (ds) {
  var d = ee.Date.parse('YYYY-MM-dd', ds);
  var col = s2.filterDate(d, d.advance(1, 'day'));
  var cover = col.geometry().intersection(aoi, 100).area(100).divide(aoi.area(100));
  return ee.Feature(null, {date: ds, t: d.millis(), cover: cover,
                           cloud: col.aggregate_max('CLOUDY_PIXEL_PERCENTAGE')});
}));
var best = dayStats.filter(ee.Filter.gte('cover', 0.99)).filter(ee.Filter.lt('cloud', 10))
                   .sort('t', false).first();
var dateStr = ee.String(best.get('date'));
var day = ee.Date.parse('YYYY-MM-dd', dateStr);
var dayCol = s2.filterDate(day, day.advance(1, 'day'));
var clear = dayCol.mosaic();
print('Sentinel-2 RGB figure: date', dateStr, 'coverage', best.get('cover'),
      'max cloud %', best.get('cloud'), 'tiles', dayCol.aggregate_array('system:index'));
Map.addLayer(clear.clip(aoi), {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB');

dateStr.evaluate(function (d) {
  Map.add(ui.Label('Sentinel-2 L2A true colour – image date: ' + d,
          {position: 'bottom-center', fontWeight: 'bold', fontSize: '16px'}));
  Export.image.toDrive({
    image: clear.select(['B4', 'B3', 'B2']).divide(3000).multiply(255).clamp(0, 255).toByte(),
    description: 'S2_RGB_' + d, fileNamePrefix: 'S2_RGB_' + d, folder: FOLDER,
    region: aoi, scale: 10, crs: CRS, maxPixels: 1e10});
});

// ---------- 2. Cloud-masked median composite -> spectral indices ------------
function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok).divide(10000);
}
var comp = s2.filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40)).map(maskS2).median();
var ndvi  = comp.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi  = comp.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = comp.normalizedDifference(['B3', 'B11']).rename('mndwi');

// ---------- 3. Night lights (VIIRS, last 12 available months) ---------------
var viirsCol = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').select('avg_rad');
var lastV = ee.Date(viirsCol.sort('system:time_start', false).first().get('system:time_start'));
var viirs = viirsCol.filterDate(lastV.advance(-11, 'month'), lastV.advance(1, 'day')).median().rename('viirs');
print('VIIRS period ends', lastV.format('YYYY-MM'));

// ---------- 4. Terrain ------------------------------------------------------
var dem = ee.Image('USGS/SRTMGL1_003');
var elevation = dem.select('elevation').rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope');

// ---------- 5. Land cover / built-up ----------------------------------------
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');   // 2021, 10 m
var built = wc.eq(50).rename('built');
var landcover = wc.rename('landcover');
var ghs2020 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2020').select('built_surface');
var ghs2000 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2000').select('built_surface');
var builtChange = ghs2020.subtract(ghs2000).rename('built_change');           // m² per 100 m cell

// ---------- 6. Stack + export (band order = config.GEE_BANDS) ---------------
var stack = ee.Image.cat([ndvi, ndbi, mndwi, viirs, elevation, slope, built, builtChange, landcover])
              .toFloat().clip(aoi);
print('Feature stack', stack);
Map.addLayer(ndvi.clip(aoi), {min: -0.2, max: 0.8, palette: ['brown', 'yellow', 'green']}, 'NDVI', false);
Map.addLayer(viirs.clip(aoi), {min: 0, max: 40}, 'VIIRS', false);

Export.image.toDrive({
  image: stack, description: 'gee_features', fileNamePrefix: 'gee_features', folder: FOLDER,
  region: aoi, scale: 30, crs: CRS, maxPixels: 1e10, fileFormat: 'GeoTIFF'});

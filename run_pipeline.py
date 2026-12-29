"""Run the whole data pipeline in order.
    python run_pipeline.py            # real data (needs gee_features.tif + data/private/listings.csv)
    python run_pipeline.py --demo     # synthetic demo data, to test everything end-to-end
    python run_pipeline.py --skip-osm # reuse the stored OSM layers
"""
import subprocess
import sys

steps = ["src/step1_osm_layers.py", "src/step2_build_stack.py", "src/step3_build_dataset.py",
         "src/step4_spatial_autocorrelation.py", "src/step5_train_models.py", "src/step5b_robustness.py", "src/step6_value_map.py",
         "report/build_report.py"]
if "--skip-osm" in sys.argv:
    steps.remove("src/step1_osm_layers.py")
if "--demo" in sys.argv:
    steps.insert(steps.index("src/step2_build_stack.py"), "src/make_demo_data.py")
for s in steps:
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, s], check=True)
print("\nDone. Start the app with:  streamlit run app/streamlit_app.py --server.address localhost")

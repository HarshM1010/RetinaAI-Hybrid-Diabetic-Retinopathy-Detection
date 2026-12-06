
# import numpy as np
# import pytest

# from src.report_generator import generate_report


# @pytest.mark.parametrize(
#     "version",
#     ["V3", "V6"]
# )
# def test_pdf_generation(version):

#     rgb = np.zeros(
#         (224, 224, 3),
#         dtype=np.uint8
#     )

#     result = {
#         "grade": 2,
#         "label": "Moderate",
#         "version": version,
#         "processed": rgb,
#         "inference_seconds": 0.5
#     }

#     pdf = generate_report(
#         rgb,
#         result
#     )

#     assert isinstance(pdf, bytes)

#     assert pdf.startswith(b"%PDF")

#     assert len(pdf) > 1000


# def test_pdf_with_explanation():

#     rgb = np.zeros(
#         (224, 224, 3),
#         dtype=np.uint8
#     )

#     result = {
#         "grade": 2,
#         "label": "Moderate",
#         "version": "V6",
#         "processed": rgb
#     }

#     explanation = {
#         "overlay": rgb
#     }

#     pdf = generate_report(
#         rgb,
#         result,
#         explanation
#     )

#     assert pdf.startswith(b"%PDF")
# ```

# # 8. Step 7 — Run the automated tests

# Execute from the RetinaAI root:

# ```powershell
# python -m pytest tests -v
# ```

# Expected test structure:

# ```text
# tests/test_models.py::test_feature_mask[V3-976] PASSED
# tests/test_models.py::test_feature_mask[V6-1001] PASSED
# tests/test_models.py::test_prediction[V3] PASSED
# tests/test_models.py::test_prediction[V6] PASSED
# tests/test_models.py::test_repeatability[V3] PASSED
# tests/test_models.py::test_repeatability[V6] PASSED
# tests/test_models.py::test_dual_model_comparison PASSED
# tests/test_models.py::test_model_reuse PASSED
# tests/test_models.py::test_invalid_model PASSED
# tests/test_reports.py::test_pdf_generation[V3] PASSED
# tests/test_reports.py::test_pdf_generation[V6] PASSED
# tests/test_reports.py::test_pdf_with_explanation PASSED

# 12 passed
# ```

# This is our expected result, not an actual executed test result.

# Save the test output for documentation:

# ```powershell
# python -m pytest tests -v --junitxml=benchmarks/test_results.xml
# ```

# # 9. Step 8 — Manual frontend testing

# Launch RetinaAI and verify all pages before we finalize the repository.

# {@body const groups=[{name:"Home dashboard",items:["Hero renders correctly without HTML code","Metric cards display correct values","Plotly charts render correctly"]},{name:"DR Prediction",items:["Valid retinal image upload works","V6 prediction works","Standard XAI generates successfully","Detailed XAI generates successfully","PDF report opens correctly","Invalid image file handled gracefully"]},{name:"Compare Models",items:["V3 and V6 predictions both work","Inference timings display","Comparative heatmaps generate","CSV download works","Both PDF reports open correctly"]},{name:"Sample Gallery",items:["All five sample images display","Direct sample prediction works","Sample download works"]},{name:"Research and analytics",items:["V3 test accuracy displays 77.76%","V6 test accuracy displays 80.08%","Confusion matrices display","Architecture diagram loads","Research limitations are visible"]}]}
# {@body const total=groups.reduce((s,g)=>s+g.items.length,0)}
# {@body const [checked,setChecked]=DIL.useState({})}
# {@body const count=Object.values(checked).filter(Boolean).length}
# <card gap={3}>
#   <row align="center">
#     <title>RetinaAI final acceptance testing</title>
#     <spacer/>
#     <title size="2xl">{Math.round(count/total*100)}%</title>
#   </row>
#   <box height="9px" radius="full" background="surface-tertiary">
#     <box height="9px" radius="full" background="#168C91" width={`${count/total*100}%`}/>
#   </box>
#   <caption>{count} of {total} checks completed</caption>
#   {#each groups as group,i}
#     <divider/>
#     **{group.name}**
#     {#each group.items as item,j}
#       <checkbox checked={!!checked[`${i}-${j}`]} lineThrough={!!checked[`${i}-${j}`]} onChange={v=>setChecked(old=>({...old,[`${i}-${j}`]:v}))}>{item}</checkbox>
#     {/each}
#   {/each}
# </card>

# # 10. Expected final benchmark folder

# After completing these tests, you should have:

# ```text
# RetinaAI/
# └── benchmarks/
#     ├── inference_raw.csv
#     ├── inference_summary.csv
#     ├── inference_comparison.png
#     ├── benchmark_environment.json
#     ├── xai_benchmark.csv
#     ├── xai_comparison.png
#     └── test_results.xml
# ```

# These artifacts will be useful for our final report, GitHub README, performance analysis and viva.

# # 11. Remaining project development

# | Version | Stage | Status |
# |---|---|---|
# | V1–V6 | Machine learning research | Completed |
# | V7–V7.1 | Explainable AI | Completed |
# | V8 | Local deployment | Completed |
# | V8.1 | Dual-model integration | Verification pending |
# | V8.2 | Reports and sample gallery | Verification pending |
# | V8.3 | Professional UI | Implemented, testing pending |
# | V8.4 | Software testing and benchmarking | **Current stage** |
# | V9 | GitHub repository and reproducibility | Next |
# | V10 | Final report, PPT and viva | Pending |

# Execute these three commands after creating the files:

# ```powershell
# python benchmark_inference.py
# ```

# ```powershell
# python benchmark_xai.py
# ```

# ```powershell
# python -m pytest tests -v
# ```

# Send me the inference benchmark table, XAI benchmark table and Pytest results.

# The new testing scripts assume that your previous model integration and verification files are available. They have not been executed in your local environment yet.

# **Our next stage will be V9 — GitHub repository preparation, model weight management, README creation and reproducible installation.**
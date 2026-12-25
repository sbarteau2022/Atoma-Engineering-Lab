# Test documents for om_read

Real public documents, copied unchanged unless the row says otherwise. Each
sha256 is checked by `tests/test_om_read.py` before any reader runs.

| File | Source (fetched 2026-12-25) | Licence | sha256 |
|---|---|---|---|
| ufc_3_520_01.pdf | UFC 3-520-01 Interior Electrical Systems, Whole Building Design Guide (wbdg.org). Same size in bytes as the copy in the PLE dev task lv-cable-sizing. | US Government work, public domain | 0a08336d7ad94cbb44de3f92f5c344b39bf588e851cbd710ce4933f06e107970 |
| eia_table.xlsx | US Energy Information Administration, Electric Power Annual, table epa_04_01 | US Government work, public domain | 883fb76ceebfd370b966ce79a9c08523746245bcb8743a6edb7027845325b9fd |
| femp_uesc_task_order.docx | https://www.energy.gov/sites/default/files/2023-05/femp-uesc-task-order-template-working-draft.docx | US Government work, public domain | 2c046c06d84a281c0cec37e56bcfe27867d820739c696ff8acbc3ba0201d21b1 |
| ezdxf_text.dxf | https://raw.githubusercontent.com/mozman/ezdxf/master/examples_dxf/text.dxf | MIT (ezdxf, Manfred Moitzi) | 303f8a23596ad94e084f6bdf2b60350a7ae32795c77c63f67945c83ae6f5d64c |
| noaa_USW00003145_head31.csv | First 31 lines (header and 30 days) of https://www.ncei.noaa.gov/data/normals-daily/1991-2020/access/USW00003145.csv, whole file sha256 b5ef7a94820ce1a20e26fa5071bd0e6e311978c5488adc2afa4211dd8d929e55. Cut with `head -n 31`. | US Government work, public domain | a524f5960da06830ad388da76c61be174d6df2e4fc9ba1907ec624ba441890b0 |
| cpython_msg_07.eml | https://raw.githubusercontent.com/python/cpython/main/Lib/test/test_email/data/msg_07.txt, renamed to .eml | Python Software Foundation License | 8358092b45c8631df6466a2e4dc23278263b2dd2ba5765e99caba47c304dd3b5 |

The scanned-page test makes its PDF at run time from page 15 of
ufc_3_520_01.pdf, drawn as a picture at 100 dpi, so no derived file is stored.

Not stored, read by hand only: Schneider Electric single-line DE-DII.dxf
(download.se.com, vendor terms), used to check block expansion and the
linework render.

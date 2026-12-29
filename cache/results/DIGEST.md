# Results digest

13 run dump(s); newest per (experiment, train set).
cov = coverage with/without monitor | PQ = plan quality vs the satisficing planner | V1 = top-1 proposal validity |
floor = random-policy coverage, same domain+split (`-` = not measured). ZS rows first.

## Zero-shot

| experiment | feat | domain | metric | epoch | cov m/nm | PQ | V1 | floor |
|---|---|---|---|---|---|---|---|---|
| loo8_joint_no_manyblocks | joint | Manyblocks_ipcc_big | validation | 460 | 0.0/0.0 | 0.000 |     - |  0.17 |
| loo8_joint_no_manyblocks | joint | Manyblocks_ipcc_big@train | validation | 460 | 0.0/0.0 | 0.000 |     - |  1.67 |
| loo8_joint_no_spanner | joint | Spanner_ipcc | validation | 280 | 0.0/0.0 | 0.000 |     - | 43.75 |
| loo8_joint_no_spanner | joint | Spanner_ipcc@train | validation | 280 | 8.1/8.1 | 0.000 |     - | 63.39 |
| loo8_joint_no_visitall | joint | Visitall_ipcc@train | validation | 240 | 0.0/0.0 | 0.000 |   8.3 | 99.73 |
| loo8_joint_no_visitall | joint | Visitall_ipcc@train | validation | 260 | 16.0/8.8 | 0.000 |  75.2 | 99.73 |
| toy_joint | joint | Miconic_ipcc | validation | 0 | 0.0/0.0 | 0.000 |     - |  1.12 |
| toy_joint | joint | Miconic_ipcc@train | validation | 0 | 0.0/0.0 | 0.000 |     - | 88.30 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big | periodic | 0 | 5.0/0.0 | 0.000 |  64.2 |  0.17 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big | periodic | 150 | 0.5/0.0 | 0.000 |  58.2 |  0.17 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big | periodic | 300 | 1.0/0.0 | 0.000 |  56.5 |  0.17 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big | periodic | 450 | 0.0/0.0 | 0.000 |  57.9 |  0.17 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big@train | periodic | 0 | 17.5/0.0 | 0.000 |  75.9 |  1.67 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big@train | periodic | 150 | 2.0/0.0 | 0.000 |  67.2 |  1.67 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big@train | periodic | 300 | 1.0/0.0 | 0.000 |  75.3 |  1.67 |
| loo8_joint_chain_no_manyblocks | joint_chain | Manyblocks_ipcc_big@train | periodic | 450 | 1.0/0.5 | 0.000 |  72.3 |  1.67 |
| loo8_joint_chain_no_miconic | joint_chain | Miconic_ipcc | periodic | 0 | 0.0/0.0 | 0.000 |   7.4 |  1.12 |
| loo8_joint_chain_no_miconic | joint_chain | Miconic_ipcc | periodic | 150 | 0.0/0.0 | 0.000 |  51.2 |  1.12 |

## In-domain

| experiment | feat | domain | metric | epoch | cov m/nm | PQ | V1 | floor |
|---|---|---|---|---|---|---|---|---|
| all8_joint | joint | Grid_ipcc | training | 500 | 70.8/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Grid_ipcc | validation | 360 | 52.1/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Gripper_ipcc | training | 500 | 94.2/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Gripper_ipcc | validation | 360 | 91.9/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Logistics_ipcc | training | 500 | 0.0/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Logistics_ipcc | validation | 360 | 0.0/0.0 | 0.000 |     - |  0.00 |
| all8_joint | joint | Manyblocks_ipcc_big | training | 500 | 57.0/2.0 | 0.000 |     - |  0.17 |
| all8_joint | joint | Manyblocks_ipcc_big | validation | 360 | 47.5/1.5 | 0.000 |     - |  0.17 |
| all8_joint | joint | Miconic_ipcc | training | 500 | 61.3/26.9 | 0.000 |     - |  1.12 |
| all8_joint | joint | Miconic_ipcc | validation | 360 | 59.7/10.1 | 0.000 |     - |  1.12 |
| all8_joint | joint | Rovers_ipcc | training | 500 | 5.6/3.7 | 0.000 |     - | 30.86 |
| all8_joint | joint | Rovers_ipcc | validation | 360 | 5.6/3.7 | 0.000 |     - | 30.86 |
| all8_joint | joint | Spanner_ipcc | training | 500 | 1.0/1.0 | 0.000 |     - | 43.75 |
| all8_joint | joint | Spanner_ipcc | validation | 360 | 0.0/0.0 | 0.000 |     - | 43.75 |
| all8_joint | joint | Visitall_ipcc | training | 500 | 68.0/8.0 | 0.000 |     - |  6.00 |
| all8_joint | joint | Visitall_ipcc | validation | 360 | 64.0/28.0 | 0.000 |     - |  6.00 |
| loo8_joint_no_manyblocks | joint | Grid_ipcc | combined | 430 | 58.3/4.2 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Grid_ipcc | training | 500 | 45.8/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Grid_ipcc | validation | 460 | 33.3/2.1 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Gripper_ipcc | combined | 430 | 97.1/60.1 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Gripper_ipcc | training | 500 | 94.2/34.7 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Gripper_ipcc | validation | 460 | 96.0/43.9 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Logistics_ipcc | combined | 430 | 0.0/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Logistics_ipcc | training | 500 | 0.0/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Logistics_ipcc | validation | 460 | 0.0/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_manyblocks | joint | Miconic_ipcc | combined | 430 | 72.3/0.0 | 0.000 |     - |  1.12 |
| loo8_joint_no_manyblocks | joint | Miconic_ipcc | training | 500 | 36.1/0.0 | 0.000 |     - |  1.12 |
| loo8_joint_no_manyblocks | joint | Miconic_ipcc | validation | 460 | 74.8/0.0 | 0.000 |     - |  1.12 |
| loo8_joint_no_manyblocks | joint | Rovers_ipcc | combined | 430 | 3.7/0.0 | 0.000 |     - | 30.86 |
| loo8_joint_no_manyblocks | joint | Rovers_ipcc | training | 500 | 3.7/1.9 | 0.000 |     - | 30.86 |
| loo8_joint_no_manyblocks | joint | Rovers_ipcc | validation | 460 | 3.7/0.0 | 0.000 |     - | 30.86 |
| loo8_joint_no_manyblocks | joint | Spanner_ipcc | combined | 430 | 3.1/3.1 | 0.000 |     - | 43.75 |
| loo8_joint_no_manyblocks | joint | Spanner_ipcc | training | 500 | 2.1/2.1 | 0.000 |     - | 43.75 |
| loo8_joint_no_manyblocks | joint | Spanner_ipcc | validation | 460 | 1.0/1.0 | 0.000 |     - | 43.75 |
| loo8_joint_no_manyblocks | joint | Visitall_ipcc | combined | 430 | 60.0/28.0 | 0.000 |     - |  6.00 |
| loo8_joint_no_manyblocks | joint | Visitall_ipcc | training | 500 | 52.0/12.0 | 0.000 |     - |  6.00 |
| loo8_joint_no_manyblocks | joint | Visitall_ipcc | validation | 460 | 56.0/8.0 | 0.000 |     - |  6.00 |
| loo8_joint_no_spanner | joint | Grid_ipcc | training | 470 | 47.9/2.1 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Grid_ipcc | validation | 280 | 60.4/4.2 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Gripper_ipcc | training | 470 | 93.6/30.6 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Gripper_ipcc | validation | 280 | 82.7/6.9 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Logistics_ipcc | training | 470 | 0.0/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Logistics_ipcc | validation | 280 | 0.0/0.0 | 0.000 |     - |  0.00 |
| loo8_joint_no_spanner | joint | Manyblocks_ipcc_big | training | 470 | 37.0/3.5 | 0.000 |     - |  0.17 |
| loo8_joint_no_spanner | joint | Manyblocks_ipcc_big | validation | 280 | 35.0/0.0 | 0.000 |     - |  0.17 |
| loo8_joint_no_spanner | joint | Miconic_ipcc | training | 470 | 89.9/21.0 | 0.000 |     - |  1.12 |
| loo8_joint_no_spanner | joint | Miconic_ipcc | validation | 280 | 87.4/30.3 | 0.000 |     - |  1.12 |
| loo8_joint_no_spanner | joint | Rovers_ipcc | training | 470 | 5.6/3.7 | 0.000 |     - | 30.86 |
| loo8_joint_no_spanner | joint | Rovers_ipcc | validation | 280 | 3.7/3.7 | 0.000 |     - | 30.86 |
| loo8_joint_no_spanner | joint | Visitall_ipcc | training | 470 | 48.0/8.0 | 0.000 |     - |  6.00 |
| loo8_joint_no_spanner | joint | Visitall_ipcc | validation | 280 | 68.0/24.0 | 0.000 |     - |  6.00 |
| toy_joint | joint | Gripper_ipcc | validation | 0 | 0.0/0.0 | 0.000 |     - |  0.00 |
| toy_joint | joint | Manyblocks_ipcc_big | validation | 0 | 0.0/0.0 | 0.000 |     - |  0.17 |


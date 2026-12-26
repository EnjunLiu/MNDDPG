# Hardware-in-the-loop experiments

The host runs the prediction step. Four ESP32-P4 boards each run an INT16 actor, centroid guidance and the guidance law. UE5 provides motion, waves and buoyancy. The simulation commands in the main README never access hardware.

## Prepare the policies

After the four-ASV experiment, run the following commands from the repository root. The first uses CPU PyTorch and prepares 128 calibration inputs per actor from training layouts. The second requires an ESP-PPQ environment (ESP-PPQ 1.2.8, ONNX 1.17.0, CPU PyTorch 2.8.0).

~~~sh
python revised/hil/prepare.py output/inputs
python revised/hil/export_models.py output/models output/inputs
~~~

Use the two files for each ASV index 0–3 in its own model5 and model4 ESP-DL partitions. The four-object model handles node removal. [bench.cpp](bench.cpp) is the board application source for ESP-IDF 5.5.3 and ESP-DL 3.2.4. It uses cJSON, UART0, TX 37 and RX 38. [partitions.csv](partitions.csv) describes the layout used on the 16 MB boards. Adapt the layout and UART pins to the board before building. Firmware flashing is outside the Python workflow.

## Host integration

The UE5 scene, toolchain, board images and measured logs are external to this repository. The host uses pyserial 3.5. Provide four serial port names in ASV order to board_io.open_boards(ports). Close all returned boards in a finally block. Each board uses 115200 baud with a 1 s timeout. A timeout or malformed reply aborts the trial.

The application supplies a fresh connected TCP socket from the simulator at level reset. Call protocol.trial(conn, boards, case, repeat, folder) once per level and close the socket afterwards. The state stream contains JSON objects with Time, Location, Rotation, Velocity and Target_Location. The first object of each type uses the bare field name. Subsequent objects use suffixes _1, _2 and so on. The bridge uses 500 UE units per policy distance unit. The send function defines the return command schema.

1. Use the initial positions and common origin in [paired_plan.json](paired_plan.json). Collect the reactive reference with case="reactive", repeat=0 and the figure20_asvs formation.
2. Reset the simulator to table4_asvs for each (case, repeat) from protocol.sequence(). Use the same target start points. The host follows the recorded target paths for these trials. Every trial has 25 updates at 1 Hz. The start times are 3, 3.5 and 4 seconds.
3. Run the command below on the completed records to write Table 4 to standard output. The three nominal trials contribute to the timing summary. Each disturbance has three paired repetitions with the same policies. Metrics use the ten post-update states 11–20.

~~~sh
python revised/hil/summarize.py output/hil-records
~~~

The tracking measures use each target's closest active ASV. Spacing error averages absolute deviations from the desired spacing over ordered pairs of distinct active ASVs. The clock, board calls and actual UE5 trajectories are needed for measured results.

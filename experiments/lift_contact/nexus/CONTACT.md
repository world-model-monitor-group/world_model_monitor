# Run the LIBERO contact experiment on UMIACS Nexus

Connect your Mac to UMD GlobalProtect, then run the following in Terminal. The launcher copies the experiment code to Nexus and submits the entire Slurm pipeline. Once it prints the final score job ID, you can close Terminal. [UMIACS Nexus access](https://wiki.umiacs.umd.edu/umiacs/index.php/Nexus)

```bash
cd experiments/lift_contact
bash nexus/launch_contact_from_mac.sh
```

The default login is `sshetty@nexusgroup.umiacs.umd.edu`. Set `NEXUS_HOST` on your Mac if you use a different SSH alias. The jobs use the `nexus` account and `tron` partition. Collection and each VLM request one RTX A6000 under the `medium` QoS.

To request an H100 SXM for collection and each VLM, run `bash nexus/launch_contact_from_mac.sh h100`. The GPU jobs use the preemptible `scavenger` partition. The CPU stages use `tron`. Both launch commands use the same saved run and check for active jobs before submitting.

Both GPU options request up to four hours for the 40-episode collection, three hours for Guardian Thinking, and two hours each for Qwen, Guardian Vanilla, and I-FailSense. The collection limit includes baseline setup, and the model limits include loading weights. Each job releases its GPU when it finishes.

**First run.** The Nexus account needs read access to the group's GitHub repository. Collection reuses a clean checkout of the pinned commit if present. Otherwise it fetches over HTTPS and can use a GitHub SSH key configured on Nexus. I-FailSense also needs a Hugging Face account with access to the PaliGemma 2 base. The workers can read your existing Hugging Face token from the Nexus home cache or the project's scratch Hugging Face cache. If you need to log in, run `hf auth login` on Nexus with an authorized read token. [PaliGemma model access](https://huggingface.co/google/paligemma2-3b-mix-224)

## What runs

- **Collect once.** The original team baseline at commit `6b09820c449519bdfb8c7aeaa1d4f2167334534c` runs SmolVLA and OpenVLA on all ten LIBERO-Object tasks, in both the normal and half-second agent-camera-delay settings. One trial per combination gives 40 episodes. Each episode can contain multiple attempts. The baseline records both cameras, robot and object states, contact flags, actions and policy outputs.
- **Freeze the attempts.** The exporter identifies a sustained close followed by an upward command. Touching the task's target with either finger pad during that close counts as contact. The same label applies at lift onset and 0.25, 0.5 and 1 second later. The ledger retains excluded attempts and the reason for each exclusion. The eligible queries and camera frames have checksums.
- **Run four VLMs.** Qwen2.5-VL-7B, Guardian Vanilla, Guardian Thinking and I-FailSense each get one independent job on the same frozen queries. The scheduler can run these in parallel as GPUs become available. I-FailSense uses the reviewed CALVIN checkpoint. The jobs measure inference latency on Nexus hardware.
- **Score the predictions.** The score job writes `comparison.csv` with accuracy, missed-contact detection rates, false alarms and episode-bootstrap confidence intervals. `first_correct.csv` reports when each model first gave the correct answer. `model_status.csv` shows which VLMs finished and how many predictions each supplied.

## Check progress and get the files

Run these from the same directory on your Mac.

```bash
bash nexus/launch_contact_from_mac.sh status
```

When **export** says `COMPLETED`, download the team dataset. Your teammates can start at this point, while your VLMs are still running.

```bash
bash nexus/launch_contact_from_mac.sh download
```

Share `LIBERO-contact-data.tar.gz`. It contains the raw episode records, camera frames, states and policy outputs, the frozen attempts and labels, and the pose and policy prediction templates. `TEAM_HANDOFF.md` in the archive explains how to run a teammate's monitor on the same attempt IDs and add its predictions to the comparison. The Nexus pipeline runs the four VLMs. Your teammates supply the pose and policy predictions.

After the **score** job finishes, download the VLM results.

```bash
bash nexus/launch_contact_from_mac.sh results
tar -xzf LIBERO-contact-results.tar.gz
```

Both download commands accept an optional destination filename. They preserve an existing local archive. In `comparison.csv`, select `policy=ALL`, `setting=ALL` and `cohort=same_four_cutoffs` to compare the same attempts across all four times. The `eligible_at_cutoff` rows also include attempts with shorter recordings.

## If a job stops

The status command lists the Slurm job IDs and states. On Nexus, logs and receipts are under `/fs/nexus-scratch/$USER/CMSC848N/contact_at_lift/`. Open the matching `logs/contact_<stage>-<jobid>.log` for the error. `baseline_run.txt`, `dataset.path` and `results.path` point to the corresponding outputs as each stage finishes.

After the active jobs end, rerun the original launch command. It reuses completed episodes and predictions. A failed VLM can still leave results for the other models. Consult `model_status.csv` for coverage before interpreting the table. If Slurm accepted only part of a submission, its accepted job IDs are retained in `jobs.tsv`.

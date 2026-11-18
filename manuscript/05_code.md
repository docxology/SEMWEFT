# Changing the code that a model subsequently reads {#sec:code}

A model can change its future input without updating a weight. A code patch supplies a concrete intermediate object that can be applied, withheld, or replayed before the next decision. In ecological niche construction, organisms modify environmental conditions that may affect later selection [@laland1999]. Here the short causal chain is directly executable. A selected edit changes a regular Python file, a fresh model call reads its checked contents, and a second edit determines whether the resulting function passes a fixed contract. Performative prediction studies feedback between deployed decisions and later data distributions [@perdomo2020]. Our intervention holds one model and one decision policy fixed while changing the file delivered to it.

## A two-decision intervention

Twelve short Python functions compute $f(n)=a n+b$. Two visible input/output examples specify a target bias $b^\star$. At the first decision the model chooses one of two authored source patches, increment or decrement the current bias by one, using greedy next-token scores for a bounded letter menu. We branch each case after recording this one common first choice. The apply arm uses the selected patch, the suppress arm retains the initial file, and two scripted arms apply the fixed positive and negative edits. A replay independently reconstructs the apply-arm prompt and scores it a second time.

Each fixture begins as an authored Python file in a new run directory. Each arm receives its own physical copy. Apply and replay independently edit their copies, the suppress arm keeps the original bytes, and the scripted arms write their assigned changes. We reread each file, check its exact authored form, and include those bytes in the second prompt. The second decision receives fresh context containing the current file, the same examples, and the same ordered five-action menu within a case. Every arm has exactly the same token count for that case. Each action changes $b$ by an integer between $-2$ and $+2$, so every arm has exactly one successful second action. Menu order rotates across cases. We write the second edit, reread the terminal file, verify its bytes, and execute the resulting authored function on four withheld inputs, $-4,1,3,7$, and count success only when every output matches the same target across arms. The model selects a prewritten action. Its raw text never enters the interpreter.

::: {.definition #def:pairedcontrast title="Paired action contrast"}
For each fixture, let $u$ be the terminal action that would repair the *applied* state and $v$ the next entry in that menu, wrapping cyclically. Score that same ordered token pair in both the apply and suppress arms.
:::

$$
\Delta_i =
\log\frac{p(u_i\mid \mathrm{apply}_i)}{p(v_i\mid \mathrm{apply}_i)}
-\log\frac{p(u_i\mid \mathrm{suppress}_i)}{p(v_i\mid \mathrm{suppress}_i)}.
$$ {#eq:pairededit}

Using [@def:pairedcontrast] avoids silently changing the outcome definition between the two terms of [@eq:pairededit]. Separately, each arm's executable contract measures success against its own current file. The mean contrast was $+0.044$ nats. Resampling the 12 paired fixtures 5,000 times gave a descriptive percentile interval of $[-0.026,0.126]$. These fixtures share an arithmetic form. That interval summarizes sensitivity to their composition and carries no population calibration for software projects.

| Branch at decision one | Contracts passed at decision two | Complete fixtures |
|:---|---:|---:|
| Apply the selected edit | 2 | 12 |
| Suppress the selected edit | 3 | 12 |
| Scripted increment | 1 | 12 |
| Scripted decrement | 3 | 12 |
| Independent replay of apply | 2 | 12 |
: Two-decision outcomes with fixed weights, fresh follow-up prompts, and one common held-out executable contract per fixture. {#tbl:pairedsuccess}

Only one of 12 greedy follow-up actions changed between apply and suppress. For the function named *update*, the target was $3n+3$ and the initial file computed $3n+4$. The first choice increased the bias. At the next decision the suppress arm chose another increment and the apply arm chose a zero change. Both final programs computed $3n+5$ and failed the withheld contract. Replay reproduced all terminal option logits exactly. Across 12 initial files and 60 branch files, the disk-backed confirmation reproduced every recorded prompt, model score, decision and executable outcome of the initial in-memory implementation. The retained intermediate and terminal files have individual SHA-256 identities. The paired design thus exposes an effect on a later choice without establishing an improvement in task success. The counts in [@tbl:pairedsuccess] quantify the latter separately.

## A history with actual code revisions

We next followed the public `discover_projects` function in `docxology/template`. The immutable endpoints are commits `444e607e` and `ad0157b9`. We selected every first-parent integration between them that changed `infrastructure/project/discovery.py`, in integration order, and extracted the exact top-level function without importing it. From April 13 through November 10, 2026 (Pacific time), 12 module changes contained seven distinct function texts. Five transitions repeated the previous function exactly. The private research bundle records each full commit and parent, path blob ID, function SHA-256, and deduplicated text with upstream attribution. [Starting source](https://github.com/docxology/template/blob/444e607ecd9eb6144c707c1c6d8d6acb322793f9/infrastructure/project/discovery.py) · [Ending source](https://github.com/docxology/template/blob/ad0157b9020b1b0df15087e3388f3f96e72ca88a/infrastructure/project/discovery.py)

The complete function used 523 to 859 Qwen tokens. All 12 snapshots shared 163 vocabulary IDs. A vocabulary intersection cannot distinguish repeated occurrences of the same word. We therefore located contiguous eight-ID sequences that occurred exactly once in *each* snapshot. Of 221 candidate sequences, a greedy pass in the first snapshot's order selected 29 non-overlapping contexts that preserved their order throughout. We fit a single 2D PCA chart to the 29 final-token states from the first snapshot and then held it fixed. Anchor existence was selected retrospectively across all revisions, so this panel describes surviving contexts. The earliest revision supplies its geometry. When an implementation tail changes beyond those shared anchors, a separately appended identical readout cue observes the complete function.

The May 28 change introduced typed lifecycle directories and excluded selected directories from discovery. The surface token for a space followed by *project* (ID 2390) occurs both in the sentence specifying a valid project and in a loop example. Relative to the preceding integration, their 1,024-dimensional hidden states moved by 13.76 and 12.94 in Euclidean distance. The common terminal readout moved 41.17, including a displayed displacement of 3.68 and an orthogonal displacement of 41.00. These are perpendicular components, so their squares add. The early fixed-prefix readout remained identical throughout. Independently rerunning an identical source also produced zero maximum coordinate error. [Public change introducing lifecycle directories](https://github.com/docxology/template/commit/db613f8fd0d03b5a22bcc7b520f5b8ae30bd8634)

A commit orders observations. Establishing improvement requires an external criterion, and attributing a patch requires independent authorship evidence. With fixed model weights and tokenizer, these historical movements describe differences in the model's reading of publicly observed source. The paired intervention has genuine alternate next states. Keeping those observations distinct makes it possible to use a real repository as a longitudinal example without attributing its history to the experimental model.

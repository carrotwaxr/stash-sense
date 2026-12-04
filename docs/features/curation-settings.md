# Curation Settings

These settings apply to the Stash Sense curation features: an exclusion list of content nothing may touch, the video formats you would rather not keep, how duplicate detection treats AI upscales, and which copy it keeps when one is longer. They are stored in Stash itself, so other tools can read them too.

Edit them in **Stash Sense > Settings > Curation**.

## Never touch (exclusion list)

Pick tags, groups and studios. Ids that are not numbers are ignored. A scene matching any of them is excluded:

- **A tag** excludes scenes with that tag or any of its child tags, at any depth.
- **A group** excludes scenes in that group or any of its sub-groups.
- **A studio** excludes scenes from that studio or any of its child studios, so a network covers all its sites.

For an excluded scene, Stash Sense:

- never fingerprints it (face fingerprints are skipped);
- never creates a recommendation for it, and hides any existing recommendation that names it, including a duplicate pair where only one scene is excluded;
- refuses any action on it: preview, accept, batch accept, revert, merge, delete, update, and scene identification. The refusal names the scene and points here.

Changes apply immediately after **Save**. Every write action and every analysis run reads the list fresh from Stash; the dashboard's lists refresh within a minute. When you take something off the list, the next run of each analysis checks its scenes again in full.

Stash Sense also never sends an excluded scene's fingerprints to a stash-box when looking for matches.

If Stash can't be reached, analysis runs and write actions are refused rather than risk touching an excluded scene. The dashboard keeps showing lists filtered by the last exclusion list it read.

Merging performers is refused when a performer being merged away appears in an excluded scene, because the merge rewrites the performers on those scenes.

## Disfavored formats

Two comma-separated lists: **video codecs** as Stash reports them (for example `hevc`, `av1`, `vp9`) and **containers** (for example `wmv`, `avi`).

They are taste, not quality. When Stash Sense suggests which of a scene's files to keep, a better file still wins on resolution and bitrate. A disfavored format only decides between files that are otherwise equal. With both lists empty, no codec or container is preferred.

## AI upscales

Three settings decide how [duplicate detection](duplicate-detection.md#ai-upscales) treats an AI upscale of a file you also have.

**Upscale handling** is one of:

- **No special treatment** (`none`, the default). An upscale is just another copy, and the normal quality rules decide.
- **Keep the original** (`keep_original`). An upscale always loses to an original, and only the winner is kept.
- **Keep both** (`keep_both`). An upscale loses to an original, and the set keeps the best original and the best upscale.

**Upscale name patterns** is a comma-separated list of patterns that mark a file as an upscale:

- Each pattern is a case-insensitive regular expression, searched anywhere in the text.
- A pattern with a `/` is matched against the whole path, folders included. The others are matched against the file name only.
- A pattern that is not a valid regular expression is matched as plain text.
- A comma inside `()`, `[]` or `{}` is part of the pattern, so `_\d{3,4}p` stays whole.
- Empty means the defaults.

The defaults are:

| Pattern | Matches |
| --- | --- |
| `upscal`, `topaz`, `tvai`, `starlight`, `proteus` | Common words in upscale names |
| `\bai[ -]?enhanced` | "AI enhanced", "AI-enhanced", "aienhanced" |
| `_\d{3,4}p_\d{8}` | The Topaz Video AI stamp, such as `_2160p_20240131` |
| `_scale_\d+(\.\d+)?x` | The older Topaz Video Enhance AI stamp, such as `_scale_2x_ahq-12` |
| `^(?!.*/originals).*/upscaled/` | A file in an `upscaled` folder, unless `originals` is a folder in its path too |

A Topaz encoder tag in the file always marks an upscale, whatever the patterns say.

**Guess upscales from codec and size** is off by default. When on, an av1 file counts as an upscale if it has at least 1.2 times the pixels of every non-av1 copy, or is larger than every other copy. Turn it on if you re-encode your upscales to av1 and keep the originals in other codecs.

## Longer copies

**Longer copies** decides what [duplicate detection](duplicate-detection.md#a-longer-copy) keeps when the best file is clearly shorter than another copy of the same scene. It is one of:

- **Keep both** (`keep_both`, the default). The best file and the longest file are both kept, because the longer one may hold extra content.
- **Keep the longer file** (`keep_longer`). The longest file is kept alone and the shorter copy is deleted. When the best file has at least 1.5 times the real detail of the longest, both are kept as in the default.

Choose the second if you would rather keep the fuller cut unless the shorter file is much sharper. A longest file that failed its health check is never kept this way.

## Reading the settings from other tools

The settings live in the `stash-sense` plugin's configuration in Stash. Any tool with a Stash API key can read them:

```graphql
query { configuration { plugins } }
```

`plugins["stash-sense"]` holds these curation keys, empty by default unless noted:

| Key | Contents |
| --- | --- |
| `excludeTagIds` | Tag ids |
| `excludeGroupIds` | Group ids |
| `excludeStudioIds` | Studio ids |
| `disfavoredVideoCodecs` | Lowercase codec names |
| `disfavoredContainers` | Lowercase container names |
| `upscalePolicy` | `none` (default), `keep_original` or `keep_both` |
| `upscalePatterns` | Comma-separated upscale name patterns; empty means the defaults above |
| `upscaleCodecGuess` | Boolean, off by default: guess upscales from codec and size |
| `longerCopyPolicy` | `keep_both` (default) or `keep_longer`: what to keep when the best file is clearly shorter than another copy |
| `qualityReportOnly` | Boolean, on by default: [quality flag](quality-flags.md) cards record answers and change nothing |
| `qualityGroupBroken`, `qualityGroupRip`, `qualityGroupBelowStudio`, `qualityGroupFormat` | One group id each: the work-queue group an accepted quality card adds the scene to |
| `qualityPeerPercentile` | Number from 1 to 50, default 10: the below-studio percentile |

To resolve the exclusion list to scenes, query `findScenes` with each list as a `tags`, `groups` or `studios` criterion, using `modifier: INCLUDES` and `depth: -1`, and take the union.

!!! warning "Writing the settings"
    Stash's `configurePlugin` mutation replaces the plugin's entire settings map. Read the current map, change your keys, then write the whole map back. Sending only your keys erases the others, including the sidecar URL.

The same fields also appear under Stash's **Settings > Plugins > Stash Sense** as plain text.

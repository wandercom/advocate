# Advocate v0.1.9

Changes since v0.1.8:

- Offline saved-report inspection reconciles explicit persona cost estimates against recorded totals, preserving both and labeling contradictions. Missing legacy cost metadata remains unknown/partial instead of implying zero or failed review.
- This is report-only arithmetic on supplied metadata. No provider query, review execution, verified billing, authority, or runtime changes.

# Advocate v0.1.8

Changes since v0.1.7:

- Directory input selection includes PHP, Ruby/Rails, and C# application source alongside existing languages. Extensions are case-insensitive; Gemfile and Rakefile are exact filenames.
- Documents dependency, generated and cache directory selection behavior. This is filename/source selection, not redaction, framework analysis or a claim about provider results. Direct-file and stdin selection are unchanged.

# Advocate v0.1.7

Changes since v0.1.6:

- Add offline saved-report metadata inspection through `advocate inspect REPORT.json --json`. Incomplete or inconsistent saved results remain distinct from recorded completeness; no provider call or approval is made.
- Limit source distribution contents to public package source and user documentation, excluding repository work state.

# Advocate v0.1.6

Changes since v0.1.5:

- Reconciles Claude Opus 5.5 request compatibility using the SDK's `extra_body` effort field. Existing Claude 5-family request handling is retained for other models.
- Treats exhausted full-size Anthropic completions with no response text as failed persona reviews, retaining reported token usage and estimated cost rather than presenting an empty review as successful.
- Adds an Opus 5.5 historical cost estimate for the exact model identifier and valid date-qualified variants. Estimates are not live provider pricing or evidence of model availability; ambiguous variants remain unknown.
- Includes the existing configurable Anthropic credential environment-variable ordering and fail-closed handling of explicit invalid or unsatisfied settings, and removes previously tracked generated local-path state.
- Updates ownership notices and documentation links to the canonical Wander repository.

The release candidate does not change dependencies, provider endpoints, or credential configuration. Installation commands target the intended `v0.1.6` tag in `wandercom/advocate`; they become usable after that tag is published. No live provider availability or billing claim is made.

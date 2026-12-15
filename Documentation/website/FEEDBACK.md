# FML: feedback and questions

`feedback.php` accepts private questions, feedback and corrections about FML.
Name and reply email are optional. Menu and footer links prefill the current page.
Messages are stored privately and emailed to `h.a.winther@astro.uio.no`.

## Deployment

Requires PHP 7.3+ with sessions. The default private data directory is
`fml_feedback_data/`, beside this site's folder, outside its public document root.
The PHP user must be able to create/write it. Keep it outside every public document
root; an Apache deny file is also added. The directory is ignored by Git.

Optional server environment variables:

- `FML_FEEDBACK_DATA_DIR`: absolute private storage directory outside the site.
- `FML_FEEDBACK_EMAIL`: recipient (default `h.a.winther@astro.uio.no`);
  an empty value disables mail notifications.
- `FML_FEEDBACK_FROM`: sender authorized by the host (default
  `noreply@wintherscoming.no`).

Each site has a distinct session cookie, private data directory and notification
subject. Every accepted submission appends a locked JSON line to `messages.jsonl`
with site, ID, UTC timestamp, type and submitted fields. Download/read this file
privately through SSH/SFTP; never publish it or commit it. Review and delete old
messages when no longer needed. There is no public inbox or automatic publication.

Notifications use the host's PHP `mail()` transport. Reply-To is set only for a
validated email; the From address is fixed. A notification failure is logged with
the message ID and leaves the saved message intact. Confirmation therefore says
recorded, without claiming delivery to an inbox. Verify delivery on the deployed
host with a deliberate submission and configure its mail transport if necessary.
There are no mail credentials in the source.

The form has server validation, escaped redisplay, CSRF protection and token
rotation, a hidden spam field, a one-minute session cooldown and an atomic
20-message/hour per-address limit. Network addresses are used only to derive
private HMAC rate keys, not saved with messages. The form works without JavaScript.

## Local validation

From the full Websites checkout:

```bash
PHP_BIN=/path/to/php python3 tests/test_feedback_forms.py WinthersComing_FML
```

Omit the site argument to test all three new forms. Tests start isolated temporary
servers and storage, capture all mail (never send real email), and check input,
Unicode, injection, CSRF/replay, both rate limits, redirects/refreshes, notification
failure, storage errors and confirmation safety. Temporary servers/data are removed
on exit. No CMB or AST1010 runtime dependency is needed when deploying this folder.

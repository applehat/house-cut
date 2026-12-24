# Connecting Plex

Plex is only used to read age ratings and to ask your server to rescan, and to analyse a replaced copy again, after a render. You can
connect it two ways; either way you never have to find a token by hand.

- **Sign in with Plex** (Settings tab, *Plex connection*): press the button, approve the sign-in
  in the Plex page that opens in a new tab, then pick your server and a connection (local
  addresses are listed first; you can also type a URL). The app then shows a connection test:
  the server name, each library with its folder, and whether that folder matches one of the
  app's library folders.
- **Environment variables** `PLEX_URL` and `PLEX_TOKEN` still work. When both are set they
  take precedence over the signed-in connection, and the Settings tab says so.

## Path mapping

Plex and this app often see the same media at different paths (for example
`/data/movies` in Plex and `/media/Movies` here). The connection test points out folders that
do not match and, when it can, suggests the mapping; you can also type your own prefix
mapping. It is used when looking up ratings and when asking Plex to rescan a folder.

## After a render

The app asks Plex to rescan only the folder of the new copy, in the library that holds it. Upper and lower case and
the direction of slashes do not matter, so a Windows or network path (`\\tower\Media`) matches too. When no
library contains the folder, nothing is rescanned, and the job log names the folder: add a path mapping, or add the
folder to a library in Plex.

When a render replaced a copy Plex already had, the app also asks Plex to analyse that item again. Without this Plex
keeps showing the old audio and subtitle tracks. If that request fails, the job log has a warning and the render
still counts as done.

This is tested against a stand-in server only, not yet against a real Plex server.

## What the app sends to plex.tv

This is the only place the app talks to plex.tv, and only for
signing in and finding your servers: the product name "House Cut", a random client
identifier (generated once and kept in the config folder as `plex-client-id`), the sign-in PIN
and, to read your account name and server list, your account token. No titles, file names or
library paths are ever sent. After you pick a server the app talks only to that server.

## Which token is kept

The account token is held in memory only while you choose a server and
is then forgotten. What is saved (in the config folder, file `plex-connection.json`, readable by
its owner only on Linux and macOS) is the chosen server's own access token as listed by
plex.tv, which is limited to that server. It is never written to a log or returned by any
page of the app: the app only shows "signed in as NAME, server NAME". **Sign out** deletes it.
Path mappings are saved separately in `plex-paths.json`.

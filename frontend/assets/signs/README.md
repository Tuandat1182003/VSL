# Sign assets (frontend/assets/signs/)

The frontend tries to load sign media using this pattern:

- `/assets/signs/<token>.mp4`
- `/assets/signs/<token>.webm`
- `/assets/signs/<token>.gif`
- `/assets/signs/<token>.png`
- `/assets/signs/<token>.jpg`
- `/assets/signs/<token>.jpeg`

`<token>` comes from `backend/signDictionary.json` and is URL-encoded by the frontend.

## Required token filenames

- `xin_chao.mp4` (or `.webm`)
- `cam_on.mp4`
- `xin_loi.mp4`
- `tam_biet.mp4`
- `hen_gap_lai.mp4`
- `toi.mp4`
- `ban.mp4`
- `khoe.mp4`
- `khong.mp4`
- `ten.mp4`

You can also use images (`.png/.jpg`) as a fallback.

## Notes

- Put your media directly in this folder.
- Keep the names EXACTLY matching the token string (including underscores).

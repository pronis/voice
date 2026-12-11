# Voice

Voice lets you talk to your box without opening a page. You say "hey jarvis", a short beat, and then your question, and the answer is read aloud.

## What switching it on adds

The addon needs the Voice companion, a set of speech programs that run on this computer's processor. Installing the companion is a large download (about 1.7 GB of programs, plus speech models of a few hundred megabytes each that are fetched the first time they are used), so it takes a while. The addon then adds a background service, `pronis-wake`, and a "hey jarvis" choice in the Talk panel header. The choice reads "off" until you change it. The service starts only when the companion and the cockpit sign-in are present.

## How to use it

In the Talk panel, open the "hey jarvis" choice and pick a number of quiet seconds: 2, 3, 4, 6 or 8. Say "hey jarvis", pause a moment, then ask your question. When you have been quiet for the chosen number of seconds, the question is sent as a voice turn in the live talk and the reply is spoken, from the avatar window if no page is open. While it records, every open page shows Listening. If you say nothing after the phrase for that many seconds, it goes back to waiting for the phrase. If nothing seems to listen, say the phrase again, because on a real microphone it can miss.

To use other words than "hey jarvis", click the pen beside the choice, type one to five English words, and press Enter (Escape cancels; an empty field goes back to "hey jarvis"). The choice then shows your words, and the service listens for them within a couple of seconds. Any English words work, with no training, but two or three words that rarely come up together in conversation are heard more reliably and set it off by mistake less often than one short word.

The choice is kept for this box and survives a restart. Choosing off stops the listening.

## What it stores and where it stays

The program that listens runs on this computer. While the choice is off, the microphone is closed. While it is on, the sound is analysed locally for the wake phrase and nothing is sent anywhere until the phrase is heard. After that, your question is turned into text on this computer and handed to the same assistant you use in Talk, so it goes to whichever model your Talk is set to. The wake service uses the computer's own microphone and never a Bluetooth headset's, so music or video playing through a headset is not interrupted. You can name another microphone in `~/.config/pronis/wake.env` with a line `PRONIS_WAKE_ARGS=--source <name of the source>`.

## Turning it off

Set the "hey jarvis" choice to off to close the microphone but keep the addon. To remove the addon, switch Voice off in the Marketplace. The downloaded programs and models stay on disk until you delete them.

## When it does not work

If the phrase is never heard, check that the choice is not off, that the Voice companion finished installing, and that your computer's own microphone is selected, since a headset microphone is skipped on purpose. If the service does not start, it is missing either the companion's environment or the cockpit sign-in under `~/.config/pronis/`. If you hear no answer, the surface may be down: the service keeps listening and logs the failure, then works again once the surface returns. Developer notes are in `docs/ARCHITECTURE.md`.

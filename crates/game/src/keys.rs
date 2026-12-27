//! What the keys do. The player can choose another key for each of these.
//!
//! A few keys always do the same: the arrows move the view, the digits are for groups,
//! Shift adds to the selection and Escape gives up what was begun.

use std::collections::BTreeMap;

use bevy::{ecs::system::SystemParam, prelude::*};
use serde::{Deserialize, Serialize};

use crate::settings::Settings;

/// Something that a key does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Deed {
    MoveAway,
    MoveLeft,
    MoveBack,
    MoveRight,
    TurnLeft,
    TurnRight,
    Hold,
    Defend,
    Pursue,
    SwapWeapons,
    AttackMove,
    Clear,
    IdleBuilder,
    TurnBuilding,
    PlaceAnother,
    Powers,
    Menu,
}

/// The deeds as the settings show them, in three columns.
pub const GROUPS: [(&str, &[Deed]); 3] = [
    (
        "Camera",
        &[
            Deed::MoveAway,
            Deed::MoveLeft,
            Deed::MoveBack,
            Deed::MoveRight,
            Deed::TurnLeft,
            Deed::TurnRight,
        ],
    ),
    (
        "Army",
        &[
            Deed::Hold,
            Deed::Defend,
            Deed::Pursue,
            Deed::SwapWeapons,
            Deed::AttackMove,
            Deed::Clear,
        ],
    ),
    (
        "Building and game",
        &[
            Deed::IdleBuilder,
            Deed::TurnBuilding,
            Deed::PlaceAnother,
            Deed::Powers,
            Deed::Menu,
        ],
    ),
];

/// The keys that can be chosen, and what they are called on screen and in the file.
const NAMES: [(KeyCode, &str); 83] = [
    (KeyCode::KeyA, "A"),
    (KeyCode::KeyB, "B"),
    (KeyCode::KeyC, "C"),
    (KeyCode::KeyD, "D"),
    (KeyCode::KeyE, "E"),
    (KeyCode::KeyF, "F"),
    (KeyCode::KeyG, "G"),
    (KeyCode::KeyH, "H"),
    (KeyCode::KeyI, "I"),
    (KeyCode::KeyJ, "J"),
    (KeyCode::KeyK, "K"),
    (KeyCode::KeyL, "L"),
    (KeyCode::KeyM, "M"),
    (KeyCode::KeyN, "N"),
    (KeyCode::KeyO, "O"),
    (KeyCode::KeyP, "P"),
    (KeyCode::KeyQ, "Q"),
    (KeyCode::KeyR, "R"),
    (KeyCode::KeyS, "S"),
    (KeyCode::KeyT, "T"),
    (KeyCode::KeyU, "U"),
    (KeyCode::KeyV, "V"),
    (KeyCode::KeyW, "W"),
    (KeyCode::KeyX, "X"),
    (KeyCode::KeyY, "Y"),
    (KeyCode::KeyZ, "Z"),
    (KeyCode::Digit0, "0"),
    (KeyCode::Digit1, "1"),
    (KeyCode::Digit2, "2"),
    (KeyCode::Digit3, "3"),
    (KeyCode::Digit4, "4"),
    (KeyCode::Digit5, "5"),
    (KeyCode::Digit6, "6"),
    (KeyCode::Digit7, "7"),
    (KeyCode::Digit8, "8"),
    (KeyCode::Digit9, "9"),
    (KeyCode::F1, "F1"),
    (KeyCode::F2, "F2"),
    (KeyCode::F3, "F3"),
    (KeyCode::F4, "F4"),
    (KeyCode::F5, "F5"),
    (KeyCode::F6, "F6"),
    (KeyCode::F7, "F7"),
    (KeyCode::F8, "F8"),
    (KeyCode::F9, "F9"),
    (KeyCode::F10, "F10"),
    (KeyCode::F11, "F11"),
    (KeyCode::F12, "F12"),
    (KeyCode::ArrowUp, "Up"),
    (KeyCode::ArrowDown, "Down"),
    (KeyCode::ArrowLeft, "Left"),
    (KeyCode::ArrowRight, "Right"),
    (KeyCode::ShiftLeft, "Shift"),
    (KeyCode::ControlLeft, "Ctrl"),
    (KeyCode::AltLeft, "Alt"),
    (KeyCode::Escape, "Escape"),
    (KeyCode::Space, "Space"),
    (KeyCode::Enter, "Enter"),
    (KeyCode::Tab, "Tab"),
    (KeyCode::Backspace, "Backspace"),
    (KeyCode::Insert, "Insert"),
    (KeyCode::Delete, "Delete"),
    (KeyCode::Home, "Home"),
    (KeyCode::End, "End"),
    (KeyCode::PageUp, "Page Up"),
    (KeyCode::PageDown, "Page Down"),
    (KeyCode::CapsLock, "Caps Lock"),
    (KeyCode::Backquote, "`"),
    (KeyCode::Minus, "-"),
    (KeyCode::Equal, "="),
    (KeyCode::BracketLeft, "["),
    (KeyCode::BracketRight, "]"),
    (KeyCode::Backslash, "\\"),
    (KeyCode::Semicolon, ";"),
    (KeyCode::Quote, "'"),
    (KeyCode::Comma, ","),
    (KeyCode::Period, "."),
    (KeyCode::Slash, "/"),
    (KeyCode::NumpadAdd, "Num +"),
    (KeyCode::NumpadSubtract, "Num -"),
    (KeyCode::NumpadMultiply, "Num *"),
    (KeyCode::NumpadDivide, "Num /"),
    (KeyCode::NumpadEnter, "Num Enter"),
];

/// Keys that there are two of, which do the same.
const PAIRS: [[KeyCode; 2]; 3] = [
    [KeyCode::ShiftLeft, KeyCode::ShiftRight],
    [KeyCode::ControlLeft, KeyCode::ControlRight],
    [KeyCode::AltLeft, KeyCode::AltRight],
];

impl Deed {
    pub fn all() -> impl Iterator<Item = Self> {
        GROUPS.iter().flat_map(|(_, deeds)| *deeds).copied()
    }

    pub fn name(self) -> &'static str {
        self.about().0
    }

    /// Its name, and its key until the player chooses another.
    fn about(self) -> (&'static str, KeyCode) {
        match self {
            Self::MoveAway => ("Move away", KeyCode::KeyW),
            Self::MoveLeft => ("Move left", KeyCode::KeyA),
            Self::MoveBack => ("Move back", KeyCode::KeyS),
            Self::MoveRight => ("Move right", KeyCode::KeyD),
            Self::TurnLeft => ("Turn left", KeyCode::KeyQ),
            Self::TurnRight => ("Turn right", KeyCode::KeyE),
            Self::Hold => ("Hold", KeyCode::KeyZ),
            Self::Defend => ("Defend", KeyCode::KeyX),
            Self::Pursue => ("Pursue", KeyCode::KeyC),
            Self::SwapWeapons => ("Swap blades and bows", KeyCode::KeyV),
            Self::AttackMove => ("Attack-move", KeyCode::AltLeft),
            Self::Clear => ("Clear selection", KeyCode::Escape),
            Self::IdleBuilder => ("Next idle builder", KeyCode::KeyB),
            Self::TurnBuilding => ("Turn building", KeyCode::KeyR),
            Self::PlaceAnother => ("Place another", KeyCode::ShiftLeft),
            Self::Powers => ("Powers", KeyCode::KeyP),
            Self::Menu => ("Menu", KeyCode::F10),
        }
    }
}

/// The keys the player chose. The file has only those that aren't as they were.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "BTreeMap<Deed, String>", into = "BTreeMap<Deed, String>")]
pub struct Keys(BTreeMap<Deed, KeyCode>);

impl Keys {
    pub fn key(&self, deed: Deed) -> KeyCode {
        self.0.get(&deed).copied().unwrap_or(deed.about().1)
    }

    pub fn name(&self, deed: Deed) -> &'static str {
        name(self.key(deed)).unwrap_or("?")
    }

    /// The name, if it fits in the corner of a button.
    pub fn short(&self, deed: Deed) -> Option<&'static str> {
        Some(self.name(deed)).filter(|name| name.len() <= 5)
    }

    pub fn set(&mut self, deed: Deed, key: KeyCode) {
        if key == deed.about().1 {
            self.0.remove(&deed);
        } else {
            self.0.insert(deed, key);
        }
    }

    /// What else the key of a deed does.
    pub fn other(&self, deed: Deed) -> Option<&'static str> {
        let key = self.key(deed);
        let mut others = Deed::all().filter(|other| *other != deed && self.key(*other) == key);
        others.next().map(Deed::name).or(match key {
            KeyCode::ArrowUp if deed != Deed::MoveAway => Some("Move away"),
            KeyCode::ArrowDown if deed != Deed::MoveBack => Some("Move back"),
            KeyCode::ArrowLeft if deed != Deed::MoveLeft => Some("Move left"),
            KeyCode::ArrowRight if deed != Deed::MoveRight => Some("Move right"),
            _ if name(key).is_some_and(|name| name.parse::<u8>().is_ok()) => Some("Groups"),
            _ => None,
        })
    }

    pub fn is_down(&self, keys: &ButtonInput<KeyCode>, deed: Deed) -> bool {
        both(self.key(deed)).any(|key| keys.pressed(key))
    }

    pub fn just_down(&self, keys: &ButtonInput<KeyCode>, deed: Deed) -> bool {
        both(self.key(deed)).any(|key| keys.just_pressed(key))
    }
}

impl From<Keys> for BTreeMap<Deed, String> {
    fn from(keys: Keys) -> Self {
        let named = |(deed, key)| Some((deed, name(key)?.to_owned()));
        keys.0.into_iter().filter_map(named).collect()
    }
}

impl TryFrom<BTreeMap<Deed, String>> for Keys {
    type Error = String;

    fn try_from(names: BTreeMap<Deed, String>) -> Result<Self, String> {
        let mut keys = Self::default();
        for (deed, wanted) in names {
            let known = NAMES.iter().find(|(_, name)| *name == wanted);
            let (key, _) = known.ok_or_else(|| format!("there is no key \"{wanted}\""))?;
            keys.set(deed, *key);
        }
        Ok(keys)
    }
}

/// The key itself, and the one that does the same on the other side.
fn both(key: KeyCode) -> impl Iterator<Item = KeyCode> {
    let pair = PAIRS.into_iter().find(|pair| pair[0] == key);
    pair.unwrap_or([key; 2]).into_iter()
}

fn name(key: KeyCode) -> Option<&'static str> {
    let found = NAMES.iter().find(|(known, _)| *known == key);
    found.map(|(_, name)| *name)
}

/// The key that was pressed just now, if it can be chosen.
pub fn pressed(keys: &ButtonInput<KeyCode>) -> Option<KeyCode> {
    NAMES
        .iter()
        .map(|(key, _)| *key)
        .find(|&key| both(key).any(|key| keys.just_pressed(key)))
}

/// What the player's keys want done now.
#[derive(SystemParam)]
pub struct Wanted<'w> {
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    settings: Option<Res<'w, Settings>>,
}

impl Wanted<'_> {
    /// Whether the key was pressed just now.
    pub fn just(&self, deed: Deed) -> bool {
        self.has(deed, Keys::just_down)
    }

    /// Whether the key is held down.
    pub fn is(&self, deed: Deed) -> bool {
        self.has(deed, Keys::is_down)
    }

    fn has(&self, deed: Deed, check: fn(&Keys, &ButtonInput<KeyCode>, Deed) -> bool) -> bool {
        let Some(keys) = &self.keys else { return false };
        match &self.settings {
            Some(settings) => check(&settings.keys, keys, deed),
            None => check(&Keys::default(), keys, deed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_deed_has_a_key_of_its_own() {
        let keys = Keys::default();
        assert_eq!(Deed::all().count(), 17);
        for deed in Deed::all() {
            assert_ne!(keys.name(deed), "?", "{deed:?}");
            assert_eq!(keys.other(deed), None, "{deed:?}");
        }
        for (place, (key, name)) in NAMES.iter().enumerate() {
            let is_same = |other: &(KeyCode, &str)| other.0 == *key || other.1 == *name;
            assert!(!NAMES[..place].iter().any(is_same), "{name} is there twice");
        }
    }

    #[test]
    fn a_key_that_does_two_things_is_told() {
        let mut keys = Keys::default();
        keys.set(Deed::Hold, KeyCode::KeyB);
        assert_eq!(keys.other(Deed::Hold), Some("Next idle builder"));
        assert_eq!(keys.other(Deed::IdleBuilder), Some("Hold"));
        keys.set(Deed::Hold, KeyCode::Digit3);
        assert_eq!(keys.other(Deed::Hold), Some("Groups"));
        assert_eq!(keys.other(Deed::IdleBuilder), None);
        keys.set(Deed::Hold, KeyCode::ArrowUp);
        assert_eq!(keys.other(Deed::Hold), Some("Move away"));
        keys.set(Deed::Hold, KeyCode::KeyZ);
        keys.set(Deed::MoveAway, KeyCode::ArrowUp);
        assert_eq!(keys.other(Deed::MoveAway), None, "it does that anyway");
    }

    #[test]
    fn the_file_has_the_changed_keys_by_name() {
        let mut keys = Keys::default();
        assert_eq!(ron::to_string(&keys).unwrap(), "{}");
        keys.set(Deed::Powers, KeyCode::PageUp);
        keys.set(Deed::AttackMove, KeyCode::ControlLeft);
        let text = ron::to_string(&keys).unwrap();
        assert_eq!(text, r#"{AttackMove:"Ctrl",Powers:"Page Up"}"#);
        assert_eq!(ron::from_str::<Keys>(&text).unwrap(), keys);
        let error = ron::from_str::<Keys>(r#"{Powers:"Any"}"#).unwrap_err();
        assert!(error.to_string().contains("Any"), "{error}");
    }

    #[test]
    fn both_shift_keys_are_one() {
        let keys = Keys::default();
        for key in [KeyCode::ShiftLeft, KeyCode::ShiftRight] {
            let mut input = ButtonInput::default();
            input.press(key);
            assert!(keys.is_down(&input, Deed::PlaceAnother));
            assert_eq!(pressed(&input), Some(KeyCode::ShiftLeft));
        }
    }
}

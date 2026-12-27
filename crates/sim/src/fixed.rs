//! Fixed-point numbers. Floats can round differently between machines, so the
//! simulation doesn't use them.

use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

const FRACTION_BITS: u32 = 16;

/// A number with 16 fractional bits.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fx(i64);

impl Fx {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1 << FRACTION_BITS);
    pub const HALF: Self = Self(1 << (FRACTION_BITS - 1));

    pub const fn from_int(value: i32) -> Self {
        Self((value as i64) << FRACTION_BITS)
    }

    /// `numerator / denominator`, rounded towards zero.
    pub const fn ratio(numerator: i32, denominator: i32) -> Self {
        Self(((numerator as i64) << FRACTION_BITS) / denominator as i64)
    }

    /// The whole number at or below this one.
    pub const fn floor(self) -> i32 {
        (self.0 >> FRACTION_BITS) as i32
    }

    pub const fn abs(self) -> Self {
        Self(self.0.abs())
    }

    /// The square root, or zero for a negative number.
    pub fn sqrt(self) -> Self {
        let value = self.0.max(0) as u64;
        // Nearly all fit in 64 bits, where it takes far less time.
        if value.leading_zeros() >= FRACTION_BITS {
            return Self((value << FRACTION_BITS).isqrt() as i64);
        }
        Self((u128::from(value) << FRACTION_BITS).isqrt() as i64)
    }

    /// For drawing and messages only: never feed the result back into the simulation.
    pub fn to_f32(self) -> f32 {
        self.0 as f32 / Self::ONE.0 as f32
    }
}

/// Written as a decimal number. It is read again as the same one, as a float has more than
/// enough digits for any that can be read.
impl Serialize for Fx {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(self.0 as f64 / Self::ONE.0 as f64)
    }
}

/// Reads a decimal such as `2.5` from a data file. Parsing and scaling a decimal
/// is exactly specified, so every machine gets the same number.
impl<'de> Deserialize<'de> for Fx {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f64::deserialize(deserializer)?;
        if !value.is_finite() || value.abs() > f64::from(i32::MAX) {
            return Err(serde::de::Error::custom("number is out of range"));
        }
        Ok(Self((value * Self::ONE.0 as f64).round() as i64))
    }
}

impl Add for Fx {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl Sub for Fx {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

impl Mul for Fx {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(((i128::from(self.0) * i128::from(other.0)) >> FRACTION_BITS) as i64)
    }
}

impl Div for Fx {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        // As for roots: this way takes less time and gives the same.
        if self.0.unsigned_abs().leading_zeros() > FRACTION_BITS {
            return Self((self.0 << FRACTION_BITS) / other.0);
        }
        Self(((i128::from(self.0) << FRACTION_BITS) / i128::from(other.0)) as i64)
    }
}

impl Neg for Fx {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl AddAssign for Fx {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl SubAssign for Fx {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl fmt::Debug for Fx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

/// A point or direction on the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: Fx,
    pub y: Fx,
}

impl Vec2 {
    pub const ZERO: Self = Self::new(Fx::ZERO, Fx::ZERO);

    pub const fn new(x: Fx, y: Fx) -> Self {
        Self { x, y }
    }

    pub const fn from_ints(x: i32, y: i32) -> Self {
        Self::new(Fx::from_int(x), Fx::from_int(y))
    }

    pub fn dot(self, other: Self) -> Fx {
        self.x * other.x + self.y * other.y
    }

    pub fn length(self) -> Fx {
        self.dot(self).sqrt()
    }

    /// The same direction with length one, or zero if there is no direction.
    pub fn normalized(self) -> Self {
        let length = self.length();
        if length == Fx::ZERO {
            return Self::ZERO;
        }
        Self::new(self.x / length, self.y / length)
    }

    /// Shortened to `max` if it is longer.
    pub fn clamped(self, max: Fx) -> Self {
        if self.length() <= max {
            self
        } else {
            self.normalized() * max
        }
    }

    /// Turned a quarter: from forward (+y) to right (+x).
    pub fn right(self) -> Self {
        Self::new(self.y, -self.x)
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }
}

impl Mul<Fx> for Vec2 {
    type Output = Self;
    fn mul(self, scale: Fx) -> Self {
        Self::new(self.x * scale, self.y * scale)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_is_exact_for_halves() {
        let x = Fx::ratio(5, 2);
        assert_eq!(x * Fx::from_int(2), Fx::from_int(5));
        assert_eq!(Fx::from_int(5) / Fx::from_int(2), x);
        assert_eq!(x - Fx::HALF, Fx::from_int(2));
    }

    #[test]
    fn floor_rounds_down_below_zero() {
        assert_eq!(Fx::ratio(-1, 2).floor(), -1);
        assert_eq!(Fx::ratio(3, 2).floor(), 1);
    }

    #[test]
    fn square_root_of_large_and_negative_numbers() {
        assert_eq!(Fx::from_int(1_000_000).sqrt(), Fx::from_int(1000));
        assert_eq!(Fx::from_int(-4).sqrt(), Fx::ZERO);
        // Either side of what fits in 64 bits.
        for bits in 40..62 {
            for value in [(1i64 << bits) - 1, 1 << bits, (1 << bits) + 12_345] {
                let exact = (u128::from(value as u64) << FRACTION_BITS).isqrt();
                assert_eq!(Fx(value).sqrt(), Fx(exact as i64), "{value}");
            }
        }
    }

    #[test]
    fn division_is_the_same_for_small_and_large_numbers() {
        for bits in 40..62 {
            for value in [
                (1i64 << bits) - 1,
                1 << bits,
                -(1 << bits),
                -(1 << bits) - 7,
            ] {
                for by in [3, -70_000, 1 << 20, 987_654_321] {
                    let exact = (i128::from(value) << FRACTION_BITS) / i128::from(by);
                    assert_eq!(Fx(value) / Fx(by), Fx(exact as i64), "{value} / {by}");
                }
            }
        }
    }

    #[test]
    fn vectors_normalize_and_clamp() {
        let v = Vec2::from_ints(3, 4);
        assert_eq!(v.length(), Fx::from_int(5));
        assert_eq!(v.clamped(Fx::from_int(9)), v);
        let error = (v.clamped(Fx::ONE).length() - Fx::ONE).abs();
        assert!(error < Fx::ratio(1, 1000), "off by {error:?}");
        assert_eq!(Vec2::ZERO.normalized(), Vec2::ZERO);
    }

    #[test]
    fn right_of_forward_is_positive_x() {
        assert_eq!(Vec2::from_ints(0, 1).right(), Vec2::from_ints(1, 0));
    }
}

package opus

import (
	"errors"
	"reflect"
	"testing"
)

// TestZeroValueMethodsDoNotPanic calls every exported method of the four codec
// types on a zero value, which no constructor initialized. None may panic: an error
// result is errUninitialized and no exported sentinel, and every other result is
// its type's zero value. Reflection finds the methods, so one added later is
// covered without a new case. A method with parameters runs twice, with arguments a
// constructed codec accepts and with zero arguments (nil slices, 0), so the guard
// must come before every argument check, not only before the ones that divide by
// the channel count.
func TestZeroValueMethodsDoNotPanic(t *testing.T) {
	for _, typ := range []reflect.Type{
		reflect.TypeFor[*Encoder](), reflect.TypeFor[*MultistreamEncoder](),
		reflect.TypeFor[*Decoder](), reflect.TypeFor[*MultistreamDecoder](),
	} {
		if typ.NumMethod() == 0 {
			t.Fatalf("%v has no exported methods; reflect on the pointer type", typ)
		}
		for m := range typ.Methods() {
			t.Run(typ.Elem().Name()+"."+m.Name, func(t *testing.T) {
				var accepted, zero []reflect.Value
				for in := range reflect.New(typ.Elem()).Method(m.Index).Type().Ins() {
					accepted = append(accepted, acceptedArg(t, in))
					zero = append(zero, reflect.Zero(in))
				}
				if len(accepted) == 0 {
					checkZeroValueCall(t, typ, m.Index, nil, "no arguments")
					return
				}
				checkZeroValueCall(t, typ, m.Index, accepted, "accepted arguments")
				checkZeroValueCall(t, typ, m.Index, zero, "zero arguments")
			})
		}
	}
}

// checkZeroValueCall calls method index of a fresh zero value of the pointer type
// typ with args and checks the zero-value contract, including that the call left
// the value zero (Reset does nothing, no method initializes lazily).
func checkZeroValueCall(t *testing.T, typ reflect.Type, index int, args []reflect.Value, label string) {
	t.Helper()
	recv := reflect.New(typ.Elem())
	fn := recv.Method(index)
	out, recovered := callRecover(fn, args)
	if recovered != nil {
		t.Errorf("with %s: panicked on a zero value: %v", label, recovered)
		return
	}
	if !recv.Elem().IsZero() {
		t.Errorf("with %s: the call changed the zero value", label)
	}
	for k, res := range out {
		if fn.Type().Out(k) != reflect.TypeFor[error]() {
			if !res.IsZero() {
				t.Errorf("with %s: result %d is %v, want the zero value", label, k, res)
			}
			continue
		}
		err, _ := reflect.TypeAssert[error](res)
		if !errors.Is(err, errUninitialized) {
			t.Errorf("with %s: error result is %v, want errUninitialized", label, err)
		}
		for _, s := range []error{ErrBadArg, ErrBufferTooSmall, ErrInvalidPacket, ErrInternal, ErrUnsupported} {
			if errors.Is(err, s) {
				t.Errorf("with %s: error result %v matches the sentinel %v", label, err, s)
			}
		}
	}
}

// callRecover calls fn and returns what it panicked with, so one panicking method
// fails its own subtest instead of the whole test binary.
func callRecover(fn reflect.Value, args []reflect.Value) (out []reflect.Value, recovered any) {
	defer func() { recovered = recover() }()
	return fn.Call(args), nil
}

// acceptedArg returns an argument a constructed 48 kHz stereo codec accepts, so a
// guard placed after argument validation panics or returns ErrBadArg here instead
// of passing.
func acceptedArg(t *testing.T, typ reflect.Type) reflect.Value {
	t.Helper()
	switch typ {
	case reflect.TypeFor[[]int16]():
		return reflect.ValueOf(make([]int16, 2*960)) // one 20 ms stereo frame
	case reflect.TypeFor[[]byte]():
		return reflect.ValueOf(make([]byte, 1276)) // the largest single-frame packet
	case reflect.TypeFor[int]():
		return reflect.ValueOf(5) // a valid complexity
	case reflect.TypeFor[int16]():
		return reflect.ValueOf(int16(-256)) // an output gain of -1 dB
	}
	t.Fatalf("no argument for parameter type %v; extend acceptedArg", typ)
	return reflect.Value{}
}

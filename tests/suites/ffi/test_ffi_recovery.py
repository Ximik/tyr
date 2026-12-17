#!/usr/bin/env python3
"""Adversarial fixtures for the recoverable native-export source gate."""

from pathlib import Path
import tempfile
import unittest

from check_ffi_recovery import RESULTS, audit


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tyr-ffi-recovery-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / RESULTS).parent.mkdir(parents=True)
        (self.root / "cc/src").mkdir(parents=True)
        self.results = {}
        self.declare()
        self.native('return tyr::ioCall("example", [&] { return run(); });')

    def write(self, path, source):
        (self.root / path).write_text(source)

    def declare(self, carrier="IO", symbol="lean_torch_example", module="Tyr.Core.FFI.RawTensor"):
        """Record `symbol` as GenerateFfiHeader would, as the one export of `module`."""
        self.results[module] = f"{symbol}\t{carrier}\t{module}"
        self.write(RESULTS, "\n".join(self.results.values()) + "\n")

    def native(self, body, path="cc/src/example.cpp", symbol="lean_torch_example"):
        self.write(path, f'extern "C" LEAN_EXPORT lean_object* {symbol}(b_lean_obj_arg x) {{\n{body}\n}}\n')

    def errors(self):
        return audit(self.root)[0]

    def test_guarded_io_and_except_exports(self):
        self.assertEqual(self.errors(), [])
        self.declare("Except")
        self.native('return tyr::tryCall("example", [&] { return run(); });')
        self.assertEqual(self.errors(), [])

    def test_except_export_requires_its_guard(self):
        self.declare("Except")
        self.native('return tyr::tryCall("example", [&] { return run(); });')
        self.assertEqual(self.errors(), [])
        for body in ['return run();', 'return tyr::ioCall("example", [&] { return run(); });']:
            with self.subTest(body=body):
                self.native(body)
                self.assertTrue(any("tryCall" in error for error in self.errors()))

    def test_unguarded_io_export_may_not_raise_a_recoverable_failure(self):
        self.native('return lean_io_result_mk_ok(run());')
        self.assertEqual(self.errors(), [])
        self.assertEqual(audit(self.root)[1]["unguarded IO definitions"], 1)
        for raising in ['TYR_OUTSIDE(ok, "x");', 'TYR_VALUE(ok, "x");', 'throw tyr::OutsideFailure("x");',
                        'tyr::refusalAs<tyr::ValueFailure>([&] { run(); });']:
            with self.subTest(raising=raising):
                self.native(raising + ' return lean_io_result_mk_ok(run());')
                self.assertTrue(any("outside ioCall" in error for error in self.errors()))
                self.native('return tyr::ioCall("x", [&] { ' + raising + ' return run(); });')
                self.assertEqual(self.errors(), [])

    def test_new_declaration_is_not_silently_omitted(self):
        self.declare(symbol="new_export", module="Tyr.Core.FFI.New")
        errors = self.errors()
        self.assertEqual(len(errors), 1)
        self.assertIn("Tyr.Core.FFI.New", errors[0])
        self.assertIn("no recognized native definition for new_export", errors[0])

    def test_parquet_arrow_and_disabled_variants_are_both_checked(self):
        symbol = "lean_parquet_get_metadata"
        self.declare(symbol=symbol, module="Tyr.Core.FFI.Parquet")
        guarded = 'return tyr::ioCall("metadata", [&] { return read_metadata(); });'
        unavailable = 'return tyr::ioCall("metadata", [&] { return parquet_unavailable(); });'

        def variants(enabled, disabled):
            self.write("cc/src/tyr_parquet.cpp",
                       f'#if TYR_HAS_ARROW\nlean_object* {symbol}() {{ {enabled} }}\n'
                       f'#else\nlean_object* {symbol}() {{ {disabled} }}\n#endif\n')

        variants(guarded, unavailable)
        self.assertEqual(self.errors(), [])
        self.assertEqual(audit(self.root)[1]["guarded definitions"], 3)
        variants('TYR_OUTSIDE(open(), "x"); return read_metadata();', unavailable)
        self.assertTrue(any("cc/src/tyr_parquet.cpp:2" in error for error in self.errors()))
        for disabled in ['throw tyr::OutsideFailure("x");', 'std::string message; ' + unavailable]:
            with self.subTest(disabled=disabled):
                variants(guarded, disabled)
                self.assertTrue(any("cc/src/tyr_parquet.cpp:4" in error for error in self.errors()))

    def test_polymorphic_invariant_failure_must_only_report_and_abort(self):
        self.declare("NoReturn", "lean_torch_native_invariant_failure", "Tyr.Core.FFI.Basic")
        body = ('std::fprintf(stderr, "failure: %s\\n", lean_string_cstr(message)); '
                'std::fflush(stderr); std::abort();')
        self.native(body, "cc/src/tyr.cpp", "lean_torch_native_invariant_failure")
        self.assertEqual(self.errors(), [])
        self.assertEqual(audit(self.root)[1]["noreturn definitions"], 1)
        for invalid in ['return lean_box(0);', 'allocate(); ' + body,
                        body.replace('std::abort();', 'throw error();')]:
            with self.subTest(body=invalid):
                self.native(invalid, "cc/src/tyr.cpp", "lean_torch_native_invariant_failure")
                self.assertTrue(any("must contain only" in error for error in self.errors()))

    def test_work_before_guard_is_rejected_including_release(self):
        for prelude in ['auto tensor = borrowTensor(x);', 'lean_dec(x);',
                        'try { return run(); } catch (...) { return error(); }']:
            with self.subTest(prelude=prelude):
                self.native(prelude + '\nreturn tyr::ioCall("x", [&] { return run(); });')
                self.assertTrue(any("no work before the guard" in error for error in self.errors()))

    def test_pre_call_argument_evaluation_is_rejected(self):
        for body in [
            'return tyr::ioCall(makeContext(), [&] { return run(); });',
            'return tyr::ioCall("x", [value = allocate()] { return run(value); });',
            'return tyr::ioCall("x", callable());',
        ]:
            with self.subTest(body=body):
                self.native(body)
                self.assertTrue(self.errors())

    def test_trailing_work_is_rejected(self):
        self.native('return tyr::ioCall("x", [&] { return run(); }); other();')
        self.assertTrue(self.errors())

    def test_every_conditional_definition_is_checked(self):
        self.write("cc/src/example.cpp", '''
#if GPU
lean_object* lean_torch_example(b_lean_obj_arg x) {
  return tyr::ioCall("x", [&] { return run(); });
}
#else
lean_object* lean_torch_example(b_lean_obj_arg x) { TYR_OUTSIDE(false, "x"); }
#endif
''')
        errors = self.errors()
        self.assertEqual(len(errors), 1)
        self.assertIn("cc/src/example.cpp:7", errors[0])

    def test_platform_variant_return_types_and_attributes_cannot_hide_body(self):
        headers = [
            'NativeResult lean_torch_example()',
            'auto lean_torch_example() -> lean_object*',
            'auto lean_torch_example() noexcept(false) -> NativeResult',
            'lean_object* lean_torch_example() [[gnu::cold]]',
            'lean_object* lean_torch_example() __attribute__((cold))',
        ]
        good = 'return tyr::ioCall("x", [&] { return run(); });'
        for header in headers:
            with self.subTest(header=header):
                # The recognized good branch must not mask a missed bad branch.
                prefix = ('using NativeResult = lean_object*;\n#if GPU\n'
                          'lean_object* lean_torch_example() { ' + good + ' }\n#else\n')
                self.write("cc/src/example.cpp", prefix + header + ' { TYR_OUTSIDE(false, "x"); }\n#endif\n')
                errors = self.errors()
                self.assertEqual(len(errors), 1)
                self.assertIn("outside ioCall", errors[0])
                self.write("cc/src/example.cpp", prefix + header + ' { ' + good + ' }\n#endif\n')
                self.assertEqual(self.errors(), [])

    def test_unsupported_platform_declarator_or_macro_fails_closed(self):
        good = ('#if GPU\nlean_object* lean_torch_example() { '
                'return tyr::ioCall("x", [&] { return run(); }); }\n#else\n')
        for other in ['lean_object* lean_torch_example() CUSTOM_ATTRIBUTE { return run(); }',
                      'DEFINE_EXPORT(lean_torch_example)']:
            with self.subTest(other=other):
                self.write("cc/src/example.cpp", good + other + '\n#endif\n')
                self.assertTrue(any("unsupported" in error for error in self.errors()))

    def test_declaration_alone_does_not_count_as_implementation(self):
        self.write("cc/src/example.cpp", 'lean_object* lean_torch_example(b_lean_obj_arg x);')
        self.assertTrue(any("no recognized native definition" in error for error in self.errors()))

    def test_literals_comments_and_nested_blocks_do_not_confuse_braces(self):
        self.native('''
// braces and a fake return } return unguarded();
return tyr::ioCall("x", [&] {
  const char* a = "} /* not a comment */";
  const char* b = R"tag({"quoted"})tag";
  const char c = '}';
  /* } { */ if (a) { return run(b, c); }
  return run();
});
''')
        self.assertEqual(self.errors(), [])

    def test_unterminated_function_fails_closed(self):
        self.write("cc/src/example.cpp", 'lean_object* lean_torch_example() {')
        self.assertTrue(any("unclosed delimiter" in error for error in self.errors()))


if __name__ == "__main__":
    unittest.main()

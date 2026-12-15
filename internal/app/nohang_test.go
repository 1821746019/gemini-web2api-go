package app

import "testing"

func TestApplyTaskSessionSlots(t *testing.T) {
	cases := []struct {
		name     string
		mc       ModelConfig
		signedIn bool
		want49   interface{}
		want98   interface{}
	}{
		{"chat_neon", Models["gemini-4-neon"], true, nil, nil},
		{"chat_hydrogen", Models["gemini-4-hydrogen"], true, nil, nil},
		{"chat_carbon", Models["gemini-4-carbon"], true, nil, nil},
		{"task_neon_signed_in", Models["gemini-4-neon-task"], true, 40, nil},
		{"task_neon_anon", Models["gemini-4-neon-task"], false, nil, nil},
		{"task_hydrogen_signed_in", Models["gemini-4-hydrogen-task"], true, 40, nil},
		{"task_carbon_signed_in", Models["gemini-4-carbon-task"], true, 40, 1},
		{"task_carbon_anon", Models["gemini-4-carbon-task"], false, nil, nil},
		{"media_image", Models["gemini-image"], true, nil, nil},
	}
	for _, c := range cases {
		inner := make([]interface{}, innerSlots)
		applyTaskSessionSlots(inner, c.mc, c.signedIn)
		if inner[49] != c.want49 || inner[98] != c.want98 {
			t.Errorf("%s: inner[49]=%v inner[98]=%v, want 49=%v 98=%v", c.name, inner[49], inner[98], c.want49, c.want98)
		}
	}
}
